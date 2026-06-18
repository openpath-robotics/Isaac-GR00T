from typing import Tuple
import math

from gr00t.configs.model.gr00t_n1d6 import Gr00tN1d6Config
from gr00t.model.modules.dit import AlternateVLDiT, DiT
from gr00t.model.modules.eagle_backbone import EagleBackbone
from gr00t.model.modules.embodiment_conditioned_mlp import (
    CategorySpecificMLP,
    MultiEmbodimentActionEncoder,
)
import torch
from torch import nn
from torch.distributions import Beta
import torch.nn.functional as F
from transformers import AutoConfig, AutoModel, PreTrainedModel
from transformers.feature_extraction_utils import BatchFeature
import tree


class Gr00tN1d6ActionHead(nn.Module):
    """Action head component for flow matching diffusion policy."""

    supports_gradient_checkpointing = True

    def __init__(self, config: Gr00tN1d6Config):
        super().__init__()
        self.config = config
        self.hidden_size = config.hidden_size
        self.input_embedding_dim = config.input_embedding_dim

        # Initialize components directly from config
        if config.use_alternate_vl_dit:
            self.model = AlternateVLDiT(
                **config.diffusion_model_cfg,
                cross_attention_dim=config.backbone_embedding_dim,
                attend_text_every_n_blocks=config.attend_text_every_n_blocks,
            )
            print("Using AlternateVLDiT for diffusion model")
        else:
            self.model = DiT(
                **config.diffusion_model_cfg, cross_attention_dim=config.backbone_embedding_dim
            )
            print("Using DiT for diffusion model")
        self.action_dim = config.max_action_dim
        self.action_horizon = config.action_horizon
        self.num_inference_timesteps = config.num_inference_timesteps

        self.state_encoder = CategorySpecificMLP(
            num_categories=config.max_num_embodiments,
            input_dim=config.max_state_dim,
            hidden_dim=self.hidden_size,
            output_dim=self.input_embedding_dim,
        )
        self.action_encoder = MultiEmbodimentActionEncoder(
            action_dim=self.action_dim,
            hidden_size=self.input_embedding_dim,
            num_embodiments=config.max_num_embodiments,
        )
        self.action_decoder = CategorySpecificMLP(
            num_categories=config.max_num_embodiments,
            input_dim=self.hidden_size,
            hidden_dim=self.hidden_size,
            output_dim=self.action_dim,
        )

        self.vlln = (
            nn.LayerNorm(config.backbone_embedding_dim) if config.use_vlln else nn.Identity()
        )

        if config.add_pos_embed:
            self.position_embedding = nn.Embedding(config.max_seq_len, self.input_embedding_dim)
            nn.init.normal_(self.position_embedding.weight, mean=0.0, std=0.02)

        # State dropout parameters
        self.state_dropout_prob = config.state_dropout_prob
        self.mask_token = (
            nn.Parameter(0.02 * torch.randn(1, 1, self.input_embedding_dim))
            if self.state_dropout_prob > 0
            else None
        )

        # State noise parameters
        self.state_additive_noise_scale = config.state_additive_noise_scale

        self.beta_dist = Beta(config.noise_beta_alpha, config.noise_beta_beta)
        self.num_timestep_buckets = config.num_timestep_buckets
        self.set_trainable_parameters(
            config.tune_projector, config.tune_diffusion_model, config.tune_vlln
        )

    def set_trainable_parameters(
        self, tune_projector: bool, tune_diffusion_model: bool, tune_vlln: bool
    ):
        self.tune_projector = tune_projector
        self.tune_diffusion_model = tune_diffusion_model
        self.tune_vlln = tune_vlln
        for p in self.parameters():
            p.requires_grad = True
        if not tune_projector:
            self.state_encoder.requires_grad_(False)
            self.action_encoder.requires_grad_(False)
            self.action_decoder.requires_grad_(False)
            if self.config.add_pos_embed:
                self.position_embedding.requires_grad_(False)
            if self.state_dropout_prob > 0:
                self.mask_token.requires_grad_(False)
        if not tune_diffusion_model:
            self.model.requires_grad_(False)
        if not tune_vlln:
            self.vlln.requires_grad_(False)
        print(f"Tune action head projector: {self.tune_projector}")
        print(f"Tune action head diffusion model: {self.tune_diffusion_model}")
        print(f"Tune action head vlln: {self.tune_vlln}")
        # Check if any parameters are still trainable. If not, print a warning.
        if not tune_projector and not tune_diffusion_model and not tune_vlln:
            for name, p in self.named_parameters():
                if p.requires_grad:
                    print(f"Action head trainable parameter: {name}")
        if not any(p.requires_grad for p in self.parameters()):
            print("Warning: No action head trainable parameters found.")

    def set_frozen_modules_to_eval_mode(self):
        """
        Huggingface will call model.train() at each training_step. To ensure
        the expected behaviors for modules like dropout, batchnorm, etc., we
        need to call model.eval() for the frozen modules.
        """
        if self.training:
            if not self.tune_projector:
                self.state_encoder.eval()
                self.action_encoder.eval()
                self.action_decoder.eval()
                if self.config.add_pos_embed:
                    self.position_embedding.eval()
            if not self.tune_diffusion_model:
                self.model.eval()

    def sample_time(self, batch_size, device, dtype):
        sample = self.beta_dist.sample([batch_size]).to(device, dtype=dtype)
        sample = (1 - sample) * self.config.noise_s
        return sample

    def process_backbone_output(self, backbone_output: BatchFeature) -> BatchFeature:
        backbone_features = backbone_output["backbone_features"]
        backbone_features = self.vlln(backbone_features)
        backbone_output["backbone_features"] = backbone_features
        return backbone_output

    def forward(self, backbone_output: BatchFeature, action_input: BatchFeature) -> BatchFeature:
        """
        Forward pass through the action head.

        Args:
            backbone_output: Output from the backbone model containing:
                - backbone_features: [B, seq_len, backbone_embedding_dim]
                - backbone_attention_mask: [B, seq_len]
            action_input: Input containing:
                - state: [B, state_dim]
                - action: [B, action_horizon, action_dim] (during training)
                - embodiment_id: [B] (embodiment IDs)
                - action_mask: [B, action_horizon, action_dim]

        Returns:
            BatchFeature containing:
                - loss: action prediction loss
        """
        # Set frozen modules to eval
        self.set_frozen_modules_to_eval_mode()

        backbone_output = self.process_backbone_output(backbone_output)

        # Get vision and language embeddings.
        vl_embeds = backbone_output.backbone_features
        device = vl_embeds.device

        # Get embodiment ID.
        embodiment_id = action_input.embodiment_id

        # Embed state.
        state_features = self.state_encoder(action_input.state, embodiment_id)

        # Dropout state features.
        if self.state_dropout_prob > 0:
            do_dropout = (
                torch.rand(state_features.shape[0], device=state_features.device)
                < self.state_dropout_prob
            )
            do_dropout = do_dropout[:, None, None].to(dtype=state_features.dtype)
            state_features = state_features * (1 - do_dropout) + self.mask_token * do_dropout

        # Add Gaussian noise to state features.
        if self.training and self.state_additive_noise_scale > 0:
            print(
                f"Adding Gaussian noise to state features with scale {self.state_additive_noise_scale}"
            )
            noise = torch.randn_like(state_features) * self.state_additive_noise_scale
            state_features = state_features + noise

        # Embed noised action trajectory.
        actions = action_input.action
        noise = torch.randn(actions.shape, device=actions.device, dtype=actions.dtype)
        t = self.sample_time(actions.shape[0], device=actions.device, dtype=actions.dtype)
        t = t[:, None, None]  # shape (B,1,1) for broadcast

        noisy_trajectory = (1 - t) * noise + t * actions
        velocity = actions - noise

        # Convert (continuous) t -> discrete if needed
        t_discretized = (t[:, 0, 0] * self.num_timestep_buckets).long()
        action_features = self.action_encoder(noisy_trajectory, t_discretized, embodiment_id)

        # Maybe add position embedding.
        if self.config.add_pos_embed:
            pos_ids = torch.arange(action_features.shape[1], dtype=torch.long, device=device)
            pos_embs = self.position_embedding(pos_ids).unsqueeze(0)
            action_features = action_features + pos_embs

        # Join vision, language, state and action embedding along sequence dimension.
        sa_embs = torch.cat((state_features, action_features), dim=1)
        vl_attn_mask = backbone_output.backbone_attention_mask

        if self.config.use_alternate_vl_dit:
            image_mask = backbone_output.image_mask
            backbone_attention_mask = backbone_output.backbone_attention_mask
            model_output, _ = self.model(
                hidden_states=sa_embs,
                encoder_hidden_states=vl_embeds,
                encoder_attention_mask=vl_attn_mask,
                timestep=t_discretized,
                return_all_hidden_states=True,
                image_mask=image_mask,
                backbone_attention_mask=backbone_attention_mask,
            )
        else:
            model_output, _ = self.model(
                hidden_states=sa_embs,
                encoder_hidden_states=vl_embeds,
                encoder_attention_mask=vl_attn_mask,
                timestep=t_discretized,
                return_all_hidden_states=True,
            )

        pred = self.action_decoder(model_output, embodiment_id)
        pred_actions = pred[:, -actions.shape[1] :]

        # Slice out only the action portion of pred and target.
        action_mask = action_input.action_mask
        action_loss = F.mse_loss(pred_actions, velocity, reduction="none") * action_mask
        loss = action_loss.sum() / (action_mask.sum() + 1e-6)

        return {
            "loss": loss,
            "action_loss": action_loss,
            "action_mask": action_mask,
            "backbone_features": vl_embeds,
            "state_features": state_features,
        }

    def _encode_features(
        self, backbone_output: BatchFeature, action_input: BatchFeature
    ) -> BatchFeature:
        """
        Encode features for the action head.

        Args:
            backbone_output: Output from the backbone model containing:
                - backbone_features: [B, seq_len, backbone_embedding_dim]
                - backbone_attention_mask: [B, seq_len]
            action_input: Input containing:
                - state: [B, state_dim]
                - embodiment_id: [B] (embodiment IDs)

        Returns:
            BatchFeature containing:
                - backbone_features: [B, seq_len, backbone_embedding_dim]
                - state_features: [B, state_horizon, input_embedding_dim]
        """
        backbone_output = self.process_backbone_output(backbone_output)

        # Get vision and language embeddings.
        vl_embeds = backbone_output.backbone_features
        embodiment_id = action_input.embodiment_id

        # Embed state.
        state_features = self.state_encoder(action_input.state, embodiment_id)

        return BatchFeature(data={"backbone_features": vl_embeds, "state_features": state_features})

    @torch.no_grad()
    def get_action_with_features(
        self,
        backbone_features: torch.Tensor,
        state_features: torch.Tensor,
        embodiment_id: torch.Tensor,
        backbone_output: BatchFeature,
    ) -> BatchFeature:
        """
        Generate actions using the flow matching diffusion process.

        Args:
            backbone_features: [B, seq_len, backbone_embedding_dim]
            state_features: [B, state_horizon, input_embedding_dim]
            embodiment_id: [B] (embodiment IDs)
            backbone_output: Output from the backbone model
        """
        vl_embeds = backbone_features

        # Set initial actions as the sampled noise.
        batch_size = vl_embeds.shape[0]
        device = vl_embeds.device
        actions = torch.randn(
            size=(batch_size, self.config.action_horizon, self.action_dim),
            dtype=vl_embeds.dtype,
            device=device,
        )

        dt = 1.0 / self.num_inference_timesteps

        # Run denoising steps.
        for t in range(self.num_inference_timesteps):
            t_cont = t / float(self.num_inference_timesteps)  # e.g. goes 0, 1/N, 2/N, ...
            t_discretized = int(t_cont * self.num_timestep_buckets)

            # Embed noised action trajectory.
            timesteps_tensor = torch.full(
                size=(batch_size,), fill_value=t_discretized, device=device
            )
            action_features = self.action_encoder(actions, timesteps_tensor, embodiment_id)
            # Add position embedding.
            if self.config.add_pos_embed:
                pos_ids = torch.arange(action_features.shape[1], dtype=torch.long, device=device)
                pos_embs = self.position_embedding(pos_ids).unsqueeze(0)
                action_features = action_features + pos_embs

            # Join vision, language, state and action embedding along sequence dimension.
            sa_embs = torch.cat((state_features, action_features), dim=1)

            # Run model forward.
            if self.config.use_alternate_vl_dit:
                model_output = self.model(
                    hidden_states=sa_embs,
                    encoder_hidden_states=vl_embeds,
                    timestep=timesteps_tensor,
                    image_mask=backbone_output.image_mask,
                    backbone_attention_mask=backbone_output.backbone_attention_mask,
                )
            else:
                model_output = self.model(
                    hidden_states=sa_embs,
                    encoder_hidden_states=vl_embeds,
                    timestep=timesteps_tensor,
                )
            pred = self.action_decoder(model_output, embodiment_id)

            pred_velocity = pred[:, -self.action_horizon :]

            # Update actions using euler integration.
            actions = actions + dt * pred_velocity
        return BatchFeature(
            data={
                "action_pred": actions,
                "backbone_features": vl_embeds,
                "state_features": state_features,
            }
        )

    @torch.no_grad()
    def get_action(self, backbone_output: BatchFeature, action_input: BatchFeature) -> BatchFeature:
        """
        Generate actions using the flow matching diffusion process.

        Args:
            backbone_output: Output from the backbone model containing:
                - backbone_features: [B, seq_len, backbone_embedding_dim]
                - backbone_attention_mask: [B, seq_len]
            action_input: Input containing:
                - state: [B, state_dim]
                - embodiment_id: [B] (embodiment IDs)

        Returns:
            BatchFeature containing:
                - action_pred: [B, action_horizon, action_dim] predicted actions
        """
        features = self._encode_features(backbone_output, action_input)
        return self.get_action_with_features(
            backbone_features=features.backbone_features,
            state_features=features.state_features,
            embodiment_id=action_input.embodiment_id,
            backbone_output=backbone_output,
        )

    @property
    def device(self):
        return next(iter(self.parameters())).device

    @property
    def dtype(self):
        return next(iter(self.parameters())).dtype

    def prepare_input(self, batch: dict) -> BatchFeature:
        """Prepare input batch for the action head."""
        return BatchFeature(data=batch)

    # ── 2026-06-18 RTC 구현 ───────────────────────────────────────────────────
    def get_action_rtc(
        self,
        backbone_features: torch.Tensor,
        state_features: torch.Tensor,
        embodiment_id: torch.Tensor,
        backbone_output: BatchFeature,
        prev_chunk: torch.Tensor,
        d: int,
        s: int,
        beta: float = 5.0,
    ) -> BatchFeature:
        """
        RTC-guided 액션 생성 (2026-06-18 RTC 구현).

        Black et al. NeurIPS 2025 Algorithm 1 GuidedInference 를 PyTorch 로 구현.

        인자:
            backbone_features: (B, seq_len, backbone_embedding_dim)
            state_features   : (B, state_horizon, input_embedding_dim)
            embodiment_id    : (B,)
            backbone_output  : AlternateVLDiT 에 필요한 부가 정보
            prev_chunk       : (B, H, actual_action_dim) — 이전 청크 (model normalized space)
                               actual_action_dim <= max_action_dim (예: openarm = 8)
            d                : inference_delay — trigger 발화 후 청크 도착까지 소비된 step 수
            s                : execute_horizon
            beta             : 최대 guidance weight (논문 기본값 = 5.0)

        반환:
            BatchFeature {"action_pred": (B, H, max_action_dim)}

        구현:
            매 denoising step 에서:
                x̂₁ = x_t + v_t*(1-t)
                e  = (y - x̂₁) * w          (prefix-weighted error)
                pinv = ∂x̂₁/∂x_t^T · e      (torch.autograd.grad, inputs=[x_t_g] 만 지정)
                c(t) = min((1-t)/t * (t²+(1-t)²)/(1-t)², β)
                v_guided = v_t + c(t) * pinv
            모델 파라미터는 inputs 에 포함되지 않으므로 gradient 누적 없음.
        """
        H        = self.action_horizon
        max_D    = self.action_dim
        actual_D = prev_chunk.shape[-1]
        B        = backbone_features.shape[0]
        device   = backbone_features.device
        dtype    = backbone_features.dtype

        # prefix attention horizon: end 이후는 자유 생성 구간
        end = max(H - s, 0)

        # Prefix guidance weights (H,)
        weights = _rtc_prefix_weights(d, end, H, device, dtype)  # (H,)

        # Backbone/state feature 는 detach — VJP 가 x_t 에만 흐르도록
        vl_embeds   = backbone_features.detach()
        state_feats = state_features.detach()
        emb_id      = embodiment_id.detach()

        # prev_chunk: (B, prev_H, actual_D) → (B, H, max_D) 제로 패딩
        # prev_H 가 모델 H 와 다를 수 있음 (delta_indices 가 model action_horizon 보다 작을 때)
        # prev_H 이후 position 은 guidance weight = 0 으로 처리
        prev_padded = torch.zeros(B, H, max_D, dtype=dtype, device=device)
        prev_H   = prev_chunk.shape[-2]        # prev_chunk: (B, prev_H, D) or (prev_H, D)
        copy_H   = min(prev_H, H)
        src      = prev_chunk.to(dtype=dtype, device=device)
        if src.ndim == 2:                      # (prev_H, D) → (1, prev_H, D)
            src = src.unsqueeze(0)
        prev_padded[:, :copy_H, :actual_D] = src[:, :copy_H, :]
        # copy_H 이후는 데이터가 없으므로 guidance 제거
        if copy_H < H:
            weights = weights.clone()
            weights[copy_H:] = 0.0

        # 순수 노이즈에서 시작
        actions = torch.randn(B, H, max_D, dtype=dtype, device=device)
        dt = 1.0 / self.num_inference_timesteps

        for step_i in range(self.num_inference_timesteps):
            t_float  = step_i / float(self.num_inference_timesteps)
            t_disc   = int(t_float * self.num_timestep_buckets)
            t_tensor = torch.full((B,), t_disc, device=device, dtype=torch.long)

            # ── VJP: torch.enable_grad() 로 gradient 활성화 ──────────────────
            with torch.enable_grad():
                x_t_g = actions.detach().requires_grad_(True)

                # Forward pass — x_t_g 를 통해 미분 가능한 그래프 생성
                a_feats = self.action_encoder(x_t_g, t_tensor, emb_id)
                if self.config.add_pos_embed:
                    pos_ids  = torch.arange(
                        a_feats.shape[1], dtype=torch.long, device=device
                    )
                    pos_embs = self.position_embedding(pos_ids).unsqueeze(0)
                    a_feats  = a_feats + pos_embs

                sa_embs = torch.cat((state_feats, a_feats), dim=1)

                if self.config.use_alternate_vl_dit:
                    model_out = self.model(
                        hidden_states=sa_embs,
                        encoder_hidden_states=vl_embeds,
                        timestep=t_tensor,
                        image_mask=backbone_output.image_mask,
                        backbone_attention_mask=backbone_output.backbone_attention_mask,
                    )
                else:
                    model_out = self.model(
                        hidden_states=sa_embs,
                        encoder_hidden_states=vl_embeds,
                        timestep=t_tensor,
                    )

                pred = self.action_decoder(model_out, emb_id)
                v_t  = pred[:, -H:]  # (B, H, max_D)

                # x̂₁: 현재 timestep 에서 예측한 최종 action
                x1_pred = x_t_g + v_t * (1.0 - t_float)

                # error: (y - x̂₁) * w, actual_D 이후는 0
                # x1_pred.detach() 로 error 자체는 상수 취급 (2차 미분 방지)
                error_full = torch.zeros_like(x1_pred)
                error_full[:, :, :actual_D] = (
                    (prev_padded[:, :, :actual_D] - x1_pred[:, :, :actual_D].detach())
                    * weights[None, :, None]
                )

                # VJP: ∂x̂₁/∂x_t^T · error_full
                # inputs=(x_t_g,) 만 지정 → 모델 파라미터에는 gradient 누적 없음
                (pinv_correction,) = torch.autograd.grad(
                    outputs=x1_pred,
                    inputs=(x_t_g,),
                    grad_outputs=error_full,
                    retain_graph=False,
                )

                v_t_det  = v_t.detach()
                pinv_det = pinv_correction.detach()

            # ── Guidance weight c(t) — 논문 수식 ─────────────────────────────
            if t_float < 1e-6:
                c = float(beta)
            else:
                inv_r2 = (t_float ** 2 + (1.0 - t_float) ** 2) / (1.0 - t_float) ** 2
                c = min((1.0 - t_float) / t_float * inv_r2, float(beta))

            # Guided Euler step
            v_guided = v_t_det + c * pinv_det
            actions  = actions.detach() + dt * v_guided

        return BatchFeature(data={"action_pred": actions.detach()})
    # ── 2026-06-18 RTC 구현 끝 ────────────────────────────────────────────────


# ── 2026-06-18 RTC 구현: prefix weights 헬퍼 ──────────────────────────────────
def _rtc_prefix_weights(
    d: int,
    end: int,
    total: int,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """
    RTC prefix guidance weights (exponential schedule).

    Black et al. "Real-Time Execution of Action Chunking Flow Policies" (NeurIPS 2025)
    Algorithm 1 GuidedInference — get_prefix_weights(d, end, total, "exp").

    인자:
        d    : inference_delay (현재 청크에서 이미 소비된 step 수)
        end  : prefix_attention_horizon = H - execute_horizon
               (이 위치 이후는 guidance = 0 → 자유롭게 생성)
        total: action_horizon H
    반환:
        weights (total,) — 값 범위 [0, 1]
        - positions 0..d-1  : weight = 1.0  (완전 고정 구간)
        - positions d..end-1: weight 지수 감소
        - positions end..H-1: weight = 0.0  (자유 생성 구간)

    주의: execute_horizon이 클수록 end가 작아져 guidance 구간이 줄어든다.
          execute_horizon=13 → end=3 (guidance 3 step),
          execute_horizon=8  → end=8 (guidance 8 step, 더 효과적).
    """
    d_clamped = min(d, end)
    indices = torch.arange(total, dtype=torch.float32, device=device)

    # Kinetix model.py get_prefix_weights() "exp" schedule 과 동일:
    # w = clip((start-1-i) / (end-start+1) + 1, 0, 1)
    # w = w * expm1(w) / (e - 1)
    denom = max(end - d_clamped + 1, 1)
    w = torch.clamp((d_clamped - 1 - indices) / denom + 1.0, 0.0, 1.0)
    w = w * torch.expm1(w) / (math.e - 1.0)
    # end 이후는 0
    w = torch.where(indices >= end, torch.zeros_like(w), w)
    return w.to(dtype=dtype)
# ── 2026-06-18 RTC 구현 끝 ────────────────────────────────────────────────────


def get_backbone_cls(config: Gr00tN1d6Config):
    if "NVEagle" in config.model_name or "nvidia/Eagle" in config.model_name:
        return EagleBackbone
    else:
        raise ValueError(f"Unsupported model name: {config.model_name}")


class Gr00tN1d6(PreTrainedModel):
    """Gr00tN1d6: Vision-Language-Action model with backbone."""

    config_class = Gr00tN1d6Config
    supports_gradient_checkpointing = True

    def __init__(
        self,
        config: Gr00tN1d6Config,
        transformers_loading_kwargs: dict = {"trust_remote_code": True},
    ):
        """
        Initialize Gr00tN1d6 model.

        Args:
            config: Model configuration
            transformers_loading_kwargs: Dict with transformers loading parameters:
                - transformers_trust_remote_code: Whether to trust remote code when loading from HF Hub
                - transformers_local_files_only: Whether to only use local files
                - model_revision: Specific model revision to use
                - transformers_cache_dir: Directory to cache downloaded models
                - transformers_access_token: HuggingFace access token for gated models

        Note: During training, transformers parameters are passed from training config.
              During inference (e.g., from_pretrained), defaults are used.
        """
        super().__init__(config)
        self.config = config

        backbone_cls = get_backbone_cls(config)
        self.backbone = backbone_cls(
            model_name=config.model_name,
            tune_llm=config.tune_llm,
            tune_visual=config.tune_visual,
            select_layer=config.select_layer,
            reproject_vision=config.reproject_vision,
            use_flash_attention=config.use_flash_attention,
            load_bf16=config.load_bf16,
            tune_top_llm_layers=config.tune_top_llm_layers,
            trainable_params_fp32=config.backbone_trainable_params_fp32,
            transformers_loading_kwargs=transformers_loading_kwargs,
        )

        # Initialize action head
        self.action_head = Gr00tN1d6ActionHead(config)
        from .processing_gr00t_n1d6 import Gr00tN1d6DataCollator

        self.collator = Gr00tN1d6DataCollator(
            model_name=config.model_name,
            model_type=config.backbone_model_type,
            transformers_loading_kwargs=transformers_loading_kwargs,
        )

    def prepare_input(self, inputs: dict) -> Tuple[BatchFeature, BatchFeature]:
        """Prepare inputs for backbone and action head."""

        # NOTE -- currently the eval code doesn't use collator, so we need to add it here
        # this should ideally be fixed upstream
        if "vlm_content" in inputs:
            # Fix for n_envs > 1: Process all environments' VLM content, not just the first
            vlm_content_list = inputs["vlm_content"]
            # Ensure vlm_content_list is always a list for consistent processing
            if not isinstance(vlm_content_list, list):
                vlm_content_list = [vlm_content_list]

            # Process all VLM contents through the collator
            prep = self.collator([{"vlm_content": vlm} for vlm in vlm_content_list])["inputs"]
            inputs.pop("vlm_content")
            inputs.update(prep)

        backbone_inputs = self.backbone.prepare_input(inputs)
        action_inputs = self.action_head.prepare_input(inputs)

        # Move to device and dtype
        def to_device_with_dtype(x):
            if torch.is_floating_point(x):
                return x.to(self.device, dtype=self.dtype)
            else:
                return x.to(self.device)

        backbone_inputs = tree.map_structure(to_device_with_dtype, backbone_inputs)
        action_inputs = tree.map_structure(to_device_with_dtype, action_inputs)

        return backbone_inputs, action_inputs

    def forward(self, inputs: dict) -> BatchFeature:
        """
        Forward pass through the complete model.

        Args:
            inputs: Dictionary containing:
                - Eagle inputs (prefixed with 'eagle_')
                - Action inputs (state, action, embodiment_id, etc.)

        Returns:
            BatchFeature containing loss and other outputs
        """
        # Prepare inputs for backbone and action head
        backbone_inputs, action_inputs = self.prepare_input(inputs)
        backbone_outputs = self.backbone(backbone_inputs)
        action_outputs = self.action_head(backbone_outputs, action_inputs)

        return action_outputs

    def get_action(self, inputs: dict) -> BatchFeature:
        """
        Generate actions using the complete model.
        """
        # Prepare inputs for backbone and action head
        backbone_inputs, action_inputs = self.prepare_input(inputs)

        # Forward through backbone
        backbone_outputs = self.backbone(backbone_inputs)
        action_outputs = self.action_head.get_action(backbone_outputs, action_inputs)

        return action_outputs

    # ── 2026-06-18 RTC 구현 ───────────────────────────────────────────────────
    def get_action_rtc(
        self,
        inputs: dict,
        prev_chunk: torch.Tensor,
        d: int,
        s: int,
        beta: float = 5.0,
    ) -> BatchFeature:
        """
        RTC-guided 액션 생성 (2026-06-18 RTC 구현).

        backbone → action_head.get_action_rtc() 로 라우팅.

        인자:
            inputs    : 기존 get_action 과 동일한 관측값 dict
            prev_chunk: (B, H, actual_D) — 이전 청크 normalized 값
            d         : inference_delay
            s         : execute_horizon
            beta      : max guidance weight
        """
        backbone_inputs, action_inputs = self.prepare_input(inputs)

        # Backbone forward: no_grad 필요 없음 (RTC 는 backbone 을 frozen 으로 취급)
        with torch.no_grad():
            backbone_outputs = self.backbone(backbone_inputs)
            features = self.action_head._encode_features(backbone_outputs, action_inputs)

        action_outputs = self.action_head.get_action_rtc(
            backbone_features=features.backbone_features,
            state_features=features.state_features,
            embodiment_id=action_inputs.embodiment_id,
            backbone_output=backbone_outputs,
            prev_chunk=prev_chunk,
            d=d,
            s=s,
            beta=beta,
        )
        return action_outputs
    # ── 2026-06-18 RTC 구현 끝 ────────────────────────────────────────────────

    @property
    def device(self):
        return next(iter(self.parameters())).device

    @property
    def dtype(self):
        return next(iter(self.parameters())).dtype


# Register the model with HuggingFace
AutoConfig.register("Gr00tN1d6", Gr00tN1d6Config)
AutoModel.register(Gr00tN1d6Config, Gr00tN1d6)
