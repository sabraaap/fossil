from collections.abc import Callable
from typing import Literal, cast

import gymnasium as gym
import torch
import torchmetrics
from lightning import LightningModule
from lightning.pytorch.utilities.types import OptimizerLRScheduler
from transformers import (
    DecisionTransformerConfig,
    DecisionTransformerGPT2Model,
    GPT2Model,
    LlamaConfig,
    LlamaModel,
)

from src.encoders import (
    CustomImageEncoder,
    CustomTextEncoder,
    ImageEncoder,
    PreTrainedImageEncoder,
    TextEncoder,
)
from src.utils import PydanticBaseModel


class TransformerPolicyInputData(PydanticBaseModel):
    timesteps: torch.Tensor
    mission_embeddings: torch.Tensor
    mission_token_mask: torch.Tensor
    rtgs: torch.Tensor
    dense_rtgs: torch.Tensor
    dense_rtgs_subgoal_success: torch.Tensor
    dense_rtgs_action_failure: torch.Tensor
    rewards: torch.Tensor
    dense_rewards: torch.Tensor
    dense_rewards_subgoal_success: torch.Tensor
    dense_rewards_action_failure: torch.Tensor
    img_obss: torch.Tensor
    rule_feedback_available: torch.Tensor
    rule_feedback_embeddings: torch.Tensor
    rule_feedback_token_mask: torch.Tensor
    task_feedback_available: torch.Tensor
    task_feedback_embeddings: torch.Tensor
    task_feedback_token_mask: torch.Tensor
    instructions_available: torch.Tensor
    instruction_embeddings: torch.Tensor
    instruction_token_mask: torch.Tensor
    actions: torch.Tensor
    attention_mask: torch.Tensor


class TransformerPolicyOutputData(PydanticBaseModel):
    image_preds: None | torch.Tensor
    image_obs_embeddings: None | torch.Tensor
    feedback_preds: None | torch.Tensor
    feedback_embeddings: None | torch.Tensor
    reward_preds: None | torch.Tensor
    action_preds: torch.Tensor
    last_hidden_state: torch.Tensor
    hidden_states: list[torch.Tensor]


decoders = {
    "standard-dt": DecisionTransformerGPT2Model,
    "llama": LlamaModel,
}

decoder_configs = {
    "standard-dt": DecisionTransformerConfig,
    "llama": LlamaConfig,
}


class TransformerPolicy(LightningModule):
    def __init__(
        self,
        decoder: DecisionTransformerGPT2Model | LlamaModel | GPT2Model,
        text_encoder: TextEncoder,
        image_encoder: ImageEncoder,
        max_ep_len: int,
        use_mission: bool,
        repeat_mission: None | bool,
        use_rtgs: bool,
        use_intermediate_rewards: bool | str,
        use_rule_feedback: bool,
        use_task_feedback: bool,
        use_instructions: bool,
        use_image_loss: bool,
        image_loss_similarity_based: bool,
        use_feedback_loss: bool,
        feedback_loss_similarity_based: bool,
        use_reward_loss: bool,
        reward_loss_ordinal: bool,
        reward_loss_two_hot: bool,
        learn_coeffs_multi_loss: bool,
        decoder_embed_positions: bool,
        obs_conditioning_order: Literal["img_obs_first", "feedback_first"],
        obs_space: gym.spaces.Box,
        project_images_llava_style: bool,
        lr_scheduler_fn: Callable,
        lr: float,
        weight_decay: float,
        output_attentions: bool,
    ) -> None:
        super().__init__()
        self.decoder = decoder
        # * We retrieve attributes from the decoder config
        # * These are set by us when the decoder instance is created
        # * Note that the hidden size attribute is named differently in the different decoders
        self.hidden_size = (
            decoder.config.hidden_size or decoder.config.d_model or decoder.config.n_embed
        )
        self.text_encoder = text_encoder
        self.image_encoder = image_encoder
        self.n_actions = decoder.config.act_dim
        self.max_ep_len = max_ep_len
        self.use_mission = use_mission
        self.repeat_mission = cast(bool, repeat_mission if use_mission else False)
        self.use_rtgs = use_rtgs
        self.use_intermediate_rewards = use_intermediate_rewards
        self.use_rule_feedback = use_rule_feedback
        self.use_task_feedback = use_task_feedback
        self.use_feedback = use_rule_feedback or use_task_feedback
        self.use_instructions = use_instructions
        assert not (
            self.use_instructions and self.use_rule_feedback
        ), "Instructions should not be used with feedback"
        assert not (
            self.use_instructions and self.use_task_feedback
        ), "Instructions should not be used with feedback"
        self.use_image_loss = use_image_loss
        self.image_loss_similarity_based = image_loss_similarity_based
        self.use_feedback_loss = use_feedback_loss
        self.feedback_loss_similarity_based = feedback_loss_similarity_based
        self.use_reward_loss = use_reward_loss
        self.reward_loss_ordinal = reward_loss_ordinal
        self.reward_loss_two_hot = reward_loss_two_hot
        self.learn_coeffs_multi_loss = learn_coeffs_multi_loss
        self.multi_loss = use_image_loss or use_feedback_loss or use_reward_loss
        self.project_images_llava_style = project_images_llava_style
        self.decoder_embed_positions = decoder_embed_positions
        self.obs_conditioning_order = obs_conditioning_order
        self.obs_space = obs_space
        self.lr = lr
        self.lr_scheduler_fn = lr_scheduler_fn
        self.weight_decay = weight_decay
        self.output_attentions = output_attentions

        # EMBEDDING LAYERS
        # ----------------

        # * We use an Embedding layer for the discrete positions (== timesteps)
        # * We add 1 to the number of timesteps to account for the padding index 0, as well as the first timestep (and final timestep for successful episodes)
        self.embed_positions = torch.nn.Embedding(
            self.max_ep_len + 3, self.hidden_size, padding_idx=0
        )

        # * We use a linear layer for the (continuous) returns
        self.embed_returns = torch.nn.Linear(1, self.hidden_size)

        # * We optionally downsample the language embeddings (mission and feedback) to the hidden size
        sample_image = self.obs_space.sample()["image"]
        with torch.no_grad():
            self.image_embedding_dims = self.image_encoder(
                torch.as_tensor(sample_image).float().permute(2, 0, 1).unsqueeze(0)
            ).shape[-1]

        # * If applicable, we use the same projection used for the CNN image encoder used in https://github.com/lcswillems/rl-starter-files/blob/master/model.py

        if (
            isinstance(self.image_encoder, PreTrainedImageEncoder)
            or self.project_images_llava_style
        ):
            self.project_image_embeddings = torch.nn.Sequential(
                torch.nn.Linear(self.image_embedding_dims, self.hidden_size),
                torch.nn.Linear(self.hidden_size, self.hidden_size),
                torch.nn.GELU(),
            )
        else:
            self.project_image_embeddings = torch.nn.Sequential(
                torch.nn.Linear(self.image_embedding_dims, self.hidden_size),
                torch.nn.ReLU(),
            )

        # * We may concurrently train an image encoder to embed the img_observations (images)
        if isinstance(self.image_encoder, CustomImageEncoder):
            self.embed_img_obss = self.image_encoder
        else:
            self.image_encoder.eval()

        # * We optionally downsample the language embeddings (mission and feedback) to the hidden size
        sample_mission = "go to the red ball"
        with torch.no_grad():
            self.language_embedding_dims = self.text_encoder([sample_mission])["embeddings"].shape[
                -1
            ]

        # * We use a Llava style projection for the text embeddings
        self.project_language_embeddings = torch.nn.Sequential(
            torch.nn.Linear(self.language_embedding_dims, self.hidden_size),
            torch.nn.Linear(self.hidden_size, self.hidden_size),
            torch.nn.GELU(),
        )

        # * We may concurrently train a text encoder to embed the img_observations (images)
        if isinstance(self.text_encoder, CustomTextEncoder):
            self.embed_text = self.text_encoder
        else:
            self.text_encoder.eval()

        # * We use an Embedding layer for the discrete actions
        # * We add 1 to the number of actions to account for the padding index 0
        self.embed_actions = torch.nn.Embedding(
            self.n_actions + 1, self.hidden_size, padding_idx=0
        )

        # * We use a layer norm for the interleaved / concatenated token embeddings
        self.embed_ln = torch.nn.LayerNorm(self.hidden_size)

        # PREDICTION HEADS
        # ----------------

        # * Note that torch CEL expects action predictions as logits so we forgoe the softmax for the purpose of training
        self.predict_actions = torch.nn.Linear(self.hidden_size, self.n_actions)

        # * We reconstruct img_observation embeddings using a linear prediction head (the custom CNN outputs are bounded using a ReLU activation, so we use the same here)
        if self.use_image_loss:
            if (
                isinstance(self.image_encoder, PreTrainedImageEncoder)
                or self.project_images_llava_style
            ):
                self.predict_image_embeddings = torch.nn.Sequential(
                    torch.nn.Linear(self.hidden_size, self.hidden_size), torch.nn.GELU()
                )
            else:
                self.predict_image_embeddings = torch.nn.Sequential(
                    torch.nn.Linear(self.hidden_size, self.hidden_size), torch.nn.ReLU()
                )

        # * We reconstruct feedback embeddings using a linear prediction head (the projected language embeddings are bounded using a GELU activation, so we use the same here)
        if self.use_feedback_loss:
            self.predict_feedback_embeddings = torch.nn.Sequential(
                torch.nn.Linear(self.hidden_size, self.hidden_size),
                torch.nn.GELU(),
            )

        if self.use_reward_loss:
            if self.reward_loss_ordinal or self.reward_loss_two_hot:
                if self.use_intermediate_rewards == "subgoal_success":
                    self.possible_reward_values = [0.0, 0.25, 0.5, 1.0]
                elif self.use_intermediate_rewards == "all":
                    self.possible_reward_values = [-0.01, 0.0, 0.25, 0.5, 0.75, 1.0]
                elif self.use_intermediate_rewards == "action_failure":
                    self.possible_reward_values = [0.0, -0.01, 1.0]
                else:
                    self.possible_reward_values = [0.0, 1.0]
            if self.reward_loss_two_hot:
                self.predict_rewards = torch.nn.Linear(
                    self.hidden_size, len(self.possible_reward_values)
                )
            else:
                if self.use_intermediate_rewards == "subgoal_success":
                    self.predict_rewards = torch.nn.Sequential(
                        torch.nn.Linear(self.hidden_size, 1), torch.nn.Sigmoid()
                    )
                # When using negative rewards (for action failures), we need to use a tanh activation to bound the predictions between -1 and 1
                else:
                    self.predict_rewards = torch.nn.Sequential(
                        torch.nn.Linear(self.hidden_size, 1), torch.nn.Tanh()
                    )

        # LOSSES
        # ------

        # * We use a cross-entropy loss for the action predictions
        self.action_loss = torch.nn.CrossEntropyLoss()

        # * If using multiple losses, we use learnable weights to balance the losses
        if self.multi_loss:
            initial_lambda_action = torch.tensor(2.0)
            if self.learn_coeffs_multi_loss:
                self.lambda_action = torch.nn.Parameter(initial_lambda_action)
            else:
                self.lambda_action = initial_lambda_action

        # * We use either a mean squared error or a similarity based loss as the image reconstruction loss. This will be set in the training/validation step
        if self.use_image_loss:
            initial_lambda_image = torch.tensor(1.0)
            if self.learn_coeffs_multi_loss:
                self.lambda_image = torch.nn.Parameter(initial_lambda_image)
            else:
                self.lambda_image = initial_lambda_image

        # * We use either a mean squared error or a similarity based loss as the feedback reconstruction loss. This will be set in the training/validation step
        if self.use_feedback_loss:
            initial_lambda_feedback = torch.tensor(1.0)
            if self.learn_coeffs_multi_loss:
                self.lambda_feedback = torch.nn.Parameter(initial_lambda_feedback)
            else:
                self.lambda_feedback = initial_lambda_feedback

        # * We use either a continuous or an ordered mean squared error loss, or a two-hot CE loss as the reward prediction loss. This will be set in the training/validation step
        if self.use_reward_loss:
            initial_lambda_reward = torch.tensor(1.0)
            if self.learn_coeffs_multi_loss:
                self.lambda_reward = torch.nn.Parameter(initial_lambda_reward)
            else:
                self.lambda_reward = initial_lambda_reward

        # ACTION ACCURACY
        # ---------------

        # * We also monitor the action prediction accuracy
        self.action_accuracy = torchmetrics.classification.Accuracy(
            task="multiclass", num_classes=int(self.n_actions + 1), ignore_index=-100
        )

        # WEIGTH INITIALISATION
        # ---------------------

        # * We use the (weight) initialisation used in HF Transformer models
        self.decoder.post_init()

        # LOGGING
        # -------

        # * We save the hyperparameters of the model to the Lightning checkpoint
        self.save_hyperparameters(ignore=["decoder", "image_encoder"])

    def forward(
        self,
        input: TransformerPolicyInputData,
        output_hidden_states: bool = True,
        output_attentions: bool = False,
    ) -> TransformerPolicyOutputData:
        batch_size, seq_len = input.timesteps.shape

        # POSITION EMBEDDINGS (TIMESTEPS)
        # -------------------------------

        input.timesteps = input.timesteps
        time_embeddings = self.embed_positions(input.timesteps)

        # RETURNS TO GO EMBEDDINGS
        # ------------------------

        # * If using intermediate rewards, we add the returns to go of the intermediate rewards to those of the final rewards
        if self.use_intermediate_rewards == "all":
            rtgs = input.dense_rtgs
        elif self.use_intermediate_rewards == "subgoal_success":
            rtgs = input.dense_rtgs_subgoal_success
        elif self.use_intermediate_rewards == "action_failure":
            rtgs = input.dense_rtgs_action_failure
        else:
            # * Returns and returns to go discounted as per original BabyAI reward function and DT implementation
            rtgs = input.rtgs

        returns_embeddings = self.embed_returns(rtgs.unsqueeze(-1)) + time_embeddings

        # IMAGE EMBEDDINGS
        # ----------------

        if isinstance(self.image_encoder, CustomImageEncoder):
            img_obs_embeddings = torch.stack(
                [self._get_image_embeddings(img_obs) for img_obs in input.img_obss],
                dim=0,
            )
        else:
            img_obs_embeddings = self._get_image_embeddings(input.img_obss)
        if img_obs_embeddings.ndim == 3:
            img_obs_embeddings = img_obs_embeddings.unsqueeze(2)
        img_obs_embeddings = img_obs_embeddings + time_embeddings.unsqueeze(2)

        # FEEDBACK / GRANULAR INSTRUCTION EMBEDDINGS
        # -------------------------------------------

        task_feedback_embeddings = self._get_text_embeddings(
            input.task_feedback_embeddings, self.use_task_feedback
        )

        rule_feedback_embeddings = self._get_text_embeddings(
            input.rule_feedback_embeddings, self.use_rule_feedback
        )

        instruction_embeddings = self._get_text_embeddings(
            input.instruction_embeddings, self.use_instructions
        )

        # * If we use both rule and task feedback, we combine task feedback embeddings and rule feedback embeddings. Since these are never provided at the same time step, we simply replace the placeholder embeddings of the rule feedback with the available task feedback embeddings.
        if self.use_task_feedback and not self.use_rule_feedback:
            feedback_embeddings = task_feedback_embeddings + time_embeddings.unsqueeze(2)
        elif not self.use_task_feedback and self.use_rule_feedback:
            feedback_embeddings = rule_feedback_embeddings + time_embeddings.unsqueeze(2)
        # * If we are not using feedback but instruction, we use the instruction embeddings (but keep the variable name as this will be used instead of feedback)
        elif self.use_instructions:
            feedback_embeddings = instruction_embeddings + time_embeddings.unsqueeze(2)
        else:
            # * We use the task_feedback_available tensor as a mask to select the task feedback embeddings where available and the rule feedback embeddings where not available (task feedback is never provided at the same step as rule feedback and vice versa)
            # * If we don't use any feedback (or instructions), we still need to pass a tensor to the decoder (which will then be masked out), so we are simply using the actual combined feedback embeddings for this purpose (but set the use_feedback flag to False)
            temp_feedback_mask = (
                input.task_feedback_available.unsqueeze(-1)
                .unsqueeze(-1)
                .expand_as(task_feedback_embeddings)
            )
            feedback_embeddings = torch.where(
                temp_feedback_mask,
                task_feedback_embeddings,
                rule_feedback_embeddings,
            ) + time_embeddings.unsqueeze(2)

        # ACTION EMBEDDINGS
        # -----------------

        action_embeddings = self.embed_actions(input.actions) + time_embeddings

        # MISSON EMBEDDINGS
        # -----------------

        mission_embeddings = self._get_text_embeddings(input.mission_embeddings, True)

        mission_embeddings = (
            mission_embeddings.unsqueeze(1).repeat(1, seq_len, 1, 1)
        ) + time_embeddings.unsqueeze(2)

        # INTERLEAVED EMBEDDINGS
        # ----------------------

        obs_tokens_embeddings = [feedback_embeddings, img_obs_embeddings]
        if self.obs_conditioning_order == "img_obs_first":
            obs_tokens_embeddings.reverse()

        # * We concatenate the embeddings for each timestep in the sequence, resulting in a tensor of shape (batch_size, seq_len, num_token_types, hidden_size) allowing for interleaving the different embeddings
        stacked_embeddings = torch.cat(
            [
                mission_embeddings,
                returns_embeddings.unsqueeze(2),
                *obs_tokens_embeddings,
                action_embeddings.unsqueeze(2),
            ],
            dim=2,
        )

        # * We convert the tensor to contain batches of sequences of format M, R_1, O_1, F_1, A_1, M, R_2, O_2, F_1, A_2, ... M, R_n, O_n, F_n, A_n and normalise the embeddings
        interleaved_embeddings = stacked_embeddings.reshape(
            batch_size, seq_len * stacked_embeddings.shape[2], self.hidden_size
        )

        normalised_embeddings = self.embed_ln(interleaved_embeddings)

        # ATTENTION MASKS
        # ---------------

        # * We get the attention masks on token type/modality level depending on whether the token type/modality is available/supposed to be used. If the token type/modality is being used, we use the timestep-level attention mask that accounts for padding at the end of the sequence.
        do_not_use_token_type_mask = torch.zeros_like(input.attention_mask)

        returns_attention_mask = (
            do_not_use_token_type_mask if not self.use_rtgs else input.attention_mask
        )
        feedback_attention_mask = (
            do_not_use_token_type_mask
            if not self.use_feedback and not self.use_instructions
            else input.attention_mask
        )
        # * We also apply timestep-level and token-level masks (same timestep, for sub-sentence level embeddings)
        feedback_attention_mask = feedback_attention_mask.unsqueeze(-1).repeat(
            1, 1, input.rule_feedback_embeddings.shape[2]
        )
        if self.use_task_feedback and not self.use_rule_feedback:
            feedback_attention_mask *= input.task_feedback_available.unsqueeze(-1)
            feedback_attention_mask *= input.task_feedback_token_mask.to(torch.bool)
        if not self.use_task_feedback and self.use_rule_feedback:
            feedback_attention_mask *= input.rule_feedback_available.unsqueeze(-1)
            feedback_attention_mask *= input.rule_feedback_token_mask.to(torch.bool)
        if self.use_task_feedback and self.use_rule_feedback:
            temp_feedback_mask = input.task_feedback_available.unsqueeze(-1).expand_as(
                input.task_feedback_token_mask
            )
            feedback_available_mask = (
                input.task_feedback_available | input.rule_feedback_available
            ).unsqueeze(-1)
            feedback_token_mask = torch.where(
                temp_feedback_mask,
                input.task_feedback_token_mask,
                input.rule_feedback_token_mask,
            ).to(torch.bool)
            combined_feedback_mask = feedback_available_mask * feedback_token_mask
            feedback_attention_mask *= combined_feedback_mask
        # * We override the feedback attention mask with the instruction attention mask if we are using instructions
        if self.use_instructions:
            instruction_attention_mask = input.attention_mask.unsqueeze(-1).repeat(
                1, 1, input.instruction_embeddings.shape[2]
            )
            instruction_attention_mask *= input.instructions_available.unsqueeze(-1)
            instruction_attention_mask *= input.instruction_token_mask
            feedback_attention_mask = instruction_attention_mask

        # * We account for the case where we want to use the mission only at the start of the sequence
        only_at_seq_start_mask = torch.zeros_like(input.attention_mask)
        only_at_seq_start_mask[:, 0] = 1
        only_at_seq_start_mask = torch.where(
            input.attention_mask == 1, only_at_seq_start_mask, input.attention_mask
        )

        mission_attention_mask = (
            do_not_use_token_type_mask
            if not self.use_mission
            else (input.attention_mask if self.repeat_mission else only_at_seq_start_mask)
        )

        mission_attention_mask = mission_attention_mask.unsqueeze(-1).repeat(
            1, 1, input.mission_embeddings.shape[1]
        )

        # * We also apply a token level attention mask to the timestep-level mission attention mask
        if self.use_mission:
            mission_token_level_atn_mask = input.mission_token_mask.unsqueeze(1).expand_as(
                mission_attention_mask
            )
            mission_attention_mask *= mission_token_level_atn_mask.to(torch.bool)

        # * We always use the img_observation and action embeddings
        img_obs_attention_mask = input.attention_mask.unsqueeze(-1)

        action_attention_mask = input.attention_mask

        # * We concatenate the token-type specific attention masks. The resulting format of is (batch_size, seq_len, num_token_types).
        obs_tokens_attention_masks = [
            feedback_attention_mask,
            img_obs_attention_mask,
        ]
        if self.obs_conditioning_order == "img_obs_first":
            obs_tokens_attention_masks.reverse()

        stacked_attention_mask = torch.cat(
            [
                mission_attention_mask,
                returns_attention_mask.unsqueeze(-1),
                *obs_tokens_attention_masks,
                action_attention_mask.unsqueeze(-1),
            ],
            dim=2,
        )

        # * We reshape same as embeddings to allow for interleaving. The resulting format of the stacked attention masks is (batch_size, seq_len * num_token_types).
        interleaved_attention_mask = stacked_attention_mask.reshape(
            batch_size, seq_len * stacked_attention_mask.shape[2]
        )

        zero_position_ids = torch.zeros(
            interleaved_attention_mask.shape,
            device=input.timesteps.device,
            dtype=torch.long,
        )

        # DECODING SEQUENCE
        # -----------------

        decoder_out = self.decoder(
            inputs_embeds=normalised_embeddings,
            attention_mask=interleaved_attention_mask,
            position_ids=zero_position_ids if not self.decoder_embed_positions else None,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
        )

        decoder_last_hidden_states = decoder_out[0]

        decoder_last_hidden_states = decoder_last_hidden_states.reshape(
            batch_size, seq_len, stacked_embeddings.shape[2], self.hidden_size
        )

        # * We permute the tensor to have the token type dimension as the second dimension
        decoder_last_hidden_states = decoder_last_hidden_states.permute(0, 2, 1, 3)

        # PREDICTIONS
        # -----------

        # * We predict actions based on feedback (or img_observations if feedback is not used)
        action_head_in = decoder_last_hidden_states[
            :,
            -2 if self.use_feedback or self.obs_conditioning_order == "feedback_first" else -3,
        ]
        action_preds = self.predict_actions(action_head_in)

        # * We predict next image img_observations based on previous actions
        if self.use_image_loss:
            img_obs_head_in = decoder_last_hidden_states[:, -1]
            image_preds = self.predict_image_embeddings(img_obs_head_in)

        # * We predict language feedback based on previous actions
        if self.use_feedback_loss:
            feedback_head_in = decoder_last_hidden_states[:, -1]
            feedback_preds = self.predict_feedback_embeddings(feedback_head_in)

        # * We predict rewards based on previous actions
        if self.use_reward_loss:
            reward_head_in = decoder_last_hidden_states[:, -1]
            reward_preds = self.predict_rewards(reward_head_in)

        return TransformerPolicyOutputData(
            image_preds=image_preds if self.use_image_loss else None,
            image_obs_embeddings=img_obs_embeddings,
            feedback_preds=feedback_preds if self.use_feedback_loss else None,
            feedback_embeddings=feedback_embeddings,
            action_preds=action_preds,
            reward_preds=reward_preds if self.use_reward_loss else None,
            last_hidden_state=decoder_out.last_hidden_state,
            hidden_states=decoder_out.hidden_states,
        )

    def training_step(self, batch):
        output = self.forward(batch, output_attentions=self.output_attentions)

        # ACTION PREDICTIONS LOSS (CE)
        # ----------------------------

        # * We reshape the action predictions to be of shape (batch_size * seq_len, n_actions)
        action_predictions = output.action_preds.reshape(-1, self.n_actions)

        # * We flatten the action targets to be of shape (batch_size * seq_len)
        action_targets = batch.actions.view(-1)
        # * We subtract 1 from the action targets so that the range of actions is [0, n_actions - 1] again (to be able to use 0 as the padding index, we add 1 during batch collation), and convert the padding to -100 to ignore it in the CE loss calculation
        action_targets = torch.where(
            action_targets == 0,
            -100,
            action_targets - 1,
        )

        action_loss = self.action_loss(action_predictions, action_targets)

        if self.multi_loss:
            losses = [action_loss]
            lambdas = [self.lambda_action]

        # IMAGE RECONSTRUCTION LOSS (MSE)
        # -------------------------------

        # * We offset the image predictions and targets by one timestep to predict the image for the next timestep
        if self.use_image_loss:
            image_predictions = output.image_preds
            image_targets = output.image_obs_embeddings

            if self.image_loss_similarity_based:
                mean_image_loss = self.custom_similarity_loss(
                    image_predictions, image_targets, batch.attention_mask
                )
            else:
                mean_image_loss = self.custom_mse_loss(
                    image_predictions, image_targets, batch.attention_mask
                )

            losses.append(mean_image_loss)
            lambdas.append(self.lambda_image)

        # FEEDBACK RECONSTRUCTION LOSS (MSE)
        # -----------------------------------

        # * We offset the feedback predictions and targets by one timestep to predict the feedback for the next timestep
        if self.use_feedback_loss:
            feedback_predictions = output.feedback_preds
            feedback_targets = output.feedback_embeddings

            if self.feedback_loss_similarity_based:
                mean_feedback_loss = self.custom_similarity_loss(
                    feedback_predictions, feedback_targets, batch.attention_mask
                )
            else:
                mean_feedback_loss = self.custom_mse_loss(
                    feedback_predictions, feedback_targets, batch.attention_mask
                )

            losses.append(mean_feedback_loss)
            lambdas.append(self.lambda_feedback)

        # REWARD PREDICTION LOSS
        # ----------------------

        # * We offset the reward predictions and targets by one timestep to predict the reward for the next timestep
        if self.use_reward_loss:
            reward_predictions = output.reward_preds.squeeze(-1)

            if self.use_intermediate_rewards == "all":
                reward_targets = batch.dense_rewards
            elif self.use_intermediate_rewards == "subgoal_success":
                reward_targets = batch.dense_rewards_subgoal_success
            elif self.use_intermediate_rewards == "action_failure":
                reward_targets = batch.dense_rewards_action_failure
            else:
                reward_targets = batch.rewards

            if self.reward_loss_ordinal:
                reward_predictions = self._find_nearest_reward(
                    reward_predictions, self.possible_reward_values
                )

            if self.reward_loss_two_hot:
                self.reward_loss = self.custom_two_hot_ce_loss
            else:
                self.reward_loss = torch.nn.MSELoss(reduction="none")

            reward_losses = self.reward_loss(
                reward_predictions[:, :-1, ...], reward_targets.squeeze(-2)[:, 1:, ...]
            )
            # * We reuse the attention mask to mask out padded tokkens, and normalise by the number of non-padding tokens
            masked_reward_losses = reward_losses * batch.attention_mask[:, 1:, ...]
            mean_reward_loss = masked_reward_losses.sum() / batch.attention_mask.sum()

            losses.append(mean_reward_loss)
            lambdas.append(self.lambda_reward)

        # WEIGHTED TOTAL LOSS FOR MULTIPLE LOSSES
        # ---------------------------------------

        if self.multi_loss:
            normed_lambdas = torch.nn.functional.softmax(torch.stack(lambdas), dim=0)
            total_loss = sum(
                [
                    lambda_ * loss
                    for lambda_, loss in zip(
                        normed_lambdas,
                        losses,
                        strict=False,
                    )
                ]
            )
        else:
            total_loss = action_loss

        # LOGGING
        # -------

        # * Note that batches arrive in shape (seq_len, batch_size, ...)
        self.log("train_loss", total_loss, batch_size=batch.timesteps.shape[1])

        self.log("train_loss(actions)", action_loss, batch_size=batch.timesteps.shape[1])

        if self.multi_loss:
            self.log("lambda_action", self.lambda_action)

        if self.use_image_loss:
            self.log(
                "train_loss(images)",
                mean_image_loss,
                batch_size=batch.timesteps.shape[1],
            )
            self.log("lambda_image", self.lambda_image)

        if self.use_feedback_loss:
            self.log(
                "train_loss(feedback)",
                mean_feedback_loss,
                batch_size=batch.timesteps.shape[1],
            )
            self.log("lambda_feedback", self.lambda_feedback)

        if self.use_reward_loss:
            self.log(
                "train_loss(reward)",
                mean_reward_loss,
                batch_size=batch.timesteps.shape[1],
            )
            self.log("lambda_reward", self.lambda_reward)

        action_accuracy = self.action_accuracy(torch.argmax(action_predictions, 1), action_targets)
        self.log(
            "train_accuracy(actions)",
            action_accuracy,
            batch_size=batch.timesteps.shape[1],
        )

        return {"loss": total_loss}

    def validation_step(self, batch):
        output = self.forward(batch, output_attentions=self.output_attentions)

        # ACTION PREDICTIONS LOSS (CE)
        # ----------------------------

        # * We reshape the action predictions to be of shape (batch_size * seq_len, n_actions)
        action_predictions = output.action_preds.reshape(-1, self.n_actions)

        # * We flatten the action targets to be of shape (batch_size * seq_len)
        action_targets = batch.actions.view(-1)
        # * We subtract 1 from the action targets so that the range of actions is [0, n_actions - 1] again (to be able to use 0 as the padding index, we add 1 during batch collation), and convert the padding to -100 to ignore it in the CE loss calculation
        action_targets = torch.where(
            action_targets == 0,
            -100,
            action_targets - 1,
        )

        action_loss = self.action_loss(action_predictions, action_targets)

        if self.multi_loss:
            losses = [action_loss]
            lambdas = [self.lambda_action]

        # IMAGE RECONSTRUCTION LOSS (MSE)
        # -------------------------------

        if self.use_image_loss:
            image_predictions = output.image_preds
            image_targets = output.image_obs_embeddings

            if self.image_loss_similarity_based:
                mean_image_loss = self.custom_similarity_loss(
                    image_predictions, image_targets, batch.attention_mask
                )
            else:
                mean_image_loss = self.custom_mse_loss(
                    image_predictions, image_targets, batch.attention_mask
                )

            losses.append(mean_image_loss)
            lambdas.append(self.lambda_image)

        # FEEDBACK RECONSTRUCTION LOSS (MSE)
        # -----------------------------------

        if self.use_feedback_loss:
            feedback_predictions = output.feedback_preds

            feedback_targets = output.feedback_embeddings

            if self.feedback_loss_similarity_based:
                mean_feedback_loss = self.custom_similarity_loss(
                    feedback_predictions, feedback_targets, batch.attention_mask
                )
            else:
                mean_feedback_loss = self.custom_mse_loss(
                    feedback_predictions, feedback_targets, batch.attention_mask
                )

            losses.append(mean_feedback_loss)
            lambdas.append(self.lambda_feedback)

        # REWARD PREDICTION LOSS
        # ----------------------

        if self.use_reward_loss:
            reward_predictions = output.reward_preds.squeeze(-1)

            if self.use_intermediate_rewards == "all":
                reward_targets = batch.dense_rewards
            elif self.use_intermediate_rewards == "subgoal_success":
                reward_targets = batch.dense_rewards_subgoal_success
            elif self.use_intermediate_rewards == "action_failure":
                reward_targets = batch.dense_rewards_action_failure
            else:
                reward_targets = batch.rewards

            if self.reward_loss_ordinal:
                reward_predictions = self._find_nearest_reward(
                    reward_predictions, self.possible_reward_values
                )

            if self.reward_loss_two_hot:
                self.reward_loss = self.custom_two_hot_ce_loss
            else:
                self.reward_loss = torch.nn.MSELoss(reduction="none")

            reward_losses = self.reward_loss(
                reward_predictions[:, :-1, ...], reward_targets.squeeze(-2)[:, 1:, ...]
            )

            # * We reuse the attention mask to mask out padded tokkens, and normalise by the number of non-padding tokens
            masked_reward_losses = reward_losses * batch.attention_mask[:, 1:, ...]
            mean_reward_loss = masked_reward_losses.sum() / batch.attention_mask.sum()

            losses.append(mean_reward_loss)
            lambdas.append(self.lambda_reward)

        # WEIGHTED TOTAL LOSS FOR MULTIPLE LOSSES
        # ---------------------------------------

        # * We calculate total loss as weighted sum of the action (CE) loss and any additional auxiliary (MSE) losses
        if self.multi_loss:
            normed_lambdas = torch.nn.functional.softmax(torch.stack(lambdas), dim=0)
            total_loss = sum(
                [lambda_ * loss for lambda_, loss in zip(normed_lambdas, losses, strict=False)]
            )

        else:
            total_loss = action_loss

        # LOGGING
        # -------

        # * Note that batches arrive in shape (seq_len, batch_size, ...)
        self.log("val_loss", total_loss, batch_size=batch.timesteps.shape[1])

        self.log("val_loss(actions)", action_loss, batch_size=batch.timesteps.shape[1])

        if self.use_image_loss:
            self.log("val_loss(images)", mean_image_loss, batch_size=batch.timesteps.shape[1])

        if self.use_feedback_loss:
            self.log(
                "val_loss(feedback)",
                mean_feedback_loss,
                batch_size=batch.timesteps.shape[1],
            )

        if self.use_reward_loss:
            self.log(
                "val_loss(rewards)",
                mean_reward_loss,
                batch_size=batch.timesteps.shape[1],
            )

        action_accuracy = self.action_accuracy(torch.argmax(action_predictions, 1), action_targets)
        self.log(
            "val_accuracy(actions)",
            action_accuracy,
            batch_size=batch.timesteps.shape[1],
        )

        return {"loss": total_loss}

    def get_action(
        self,
        input: TransformerPolicyInputData,
        temperature: float | None = None,
        topk: int | None = None,
    ) -> torch.Tensor:
        input = self.transfer_batch_to_device(input, self.device, 0)
        output = self.forward(input, output_attentions=self.output_attentions)
        action_logits = output.action_preds

        # * We do not apply temperature scaling or topk sampling if the defaults are provided for both (effectively greedy behaviour)
        if not topk and not temperature:
            action_preds = torch.argmax(action_logits, -1)
        else:
            # * We optionally apply temperature scaling
            scaled_logits = action_logits / temperature if temperature else action_logits

            # * We optionally apply top-k sampling
            if topk:
                # * We get the ogits and indices and for the top-k actions
                top_k_values, top_k_indices = torch.topk(scaled_logits, topk, dim=-1)
                # * We mask out all other logits except for the top-k actions
                top_k_logits = torch.full_like(scaled_logits, float("-inf"))
                top_k_logits.scatter_(-1, top_k_indices, top_k_values)
                final_logits = top_k_logits
            else:
                final_logits = scaled_logits

            final_probs = torch.nn.functional.softmax(final_logits, dim=-1)
            action_preds = torch.distributions.Categorical(final_probs).sample()

        latest_action = action_preds[0][-1]
        return latest_action

    def configure_optimizers(
        self,
    ) -> OptimizerLRScheduler:
        optimizer = torch.optim.AdamW(
            self.parameters(), lr=self.lr, weight_decay=self.weight_decay
        )
        lr_scheduler = self.lr_scheduler_fn(optimizer=optimizer)

        if lr_scheduler is not None:
            return {
                "optimizer": optimizer,
                "lr_scheduler": {
                    "scheduler": lr_scheduler,
                    "interval": "epoch",
                },
            }
        return optimizer

    def transfer_batch_to_device(self, batch, device, dataloader_idx):
        # * We move all tensors in the custom data structure (TransformerPolicyInputData) to the accelerator device
        if isinstance(batch, TransformerPolicyInputData):
            dtype = torch.float16 if self.dtype == torch.float16 else torch.float32
            batch.timesteps = batch.timesteps.to(device)
            batch.mission_embeddings = batch.mission_embeddings.to(device, dtype=dtype)
            batch.mission_token_mask = batch.mission_token_mask.to(device)
            batch.rtgs = batch.rtgs.to(device, dtype=dtype)
            batch.dense_rtgs = batch.dense_rtgs.to(device, dtype=dtype)
            batch.dense_rtgs_subgoal_success = batch.dense_rtgs_subgoal_success.to(
                device, dtype=dtype
            )
            batch.dense_rtgs_action_failure = batch.dense_rtgs_action_failure.to(
                device, dtype=dtype
            )
            batch.rewards = batch.rewards.to(device, dtype=dtype)
            batch.dense_rewards = batch.dense_rewards.to(device, dtype=dtype)
            batch.dense_rewards_subgoal_success = batch.dense_rewards_subgoal_success.to(
                device, dtype=dtype
            )
            batch.dense_rewards_action_failure = batch.dense_rewards_action_failure.to(
                device, dtype=dtype
            )
            batch.img_obss = batch.img_obss.to(device, dtype=dtype)
            batch.rule_feedback_available = batch.rule_feedback_available.to(device)
            batch.rule_feedback_embeddings = batch.rule_feedback_embeddings.to(device, dtype=dtype)
            batch.rule_feedback_token_mask = batch.rule_feedback_token_mask.to(device)
            batch.task_feedback_available = batch.task_feedback_available.to(device)
            batch.task_feedback_embeddings = batch.task_feedback_embeddings.to(device, dtype=dtype)
            batch.task_feedback_token_mask = batch.task_feedback_token_mask.to(device)
            batch.instructions_available = batch.instructions_available.to(device)
            batch.instruction_embeddings = batch.instruction_embeddings.to(device, dtype=dtype)
            batch.instruction_token_mask = batch.instruction_token_mask.to(device)
            batch.actions = batch.actions.to(device)
            batch.attention_mask = batch.attention_mask.to(device)
        else:
            batch = super().transfer_batch_to_device(batch, device, dataloader_idx)
        return batch

    def custom_mse_loss(self, predictions, targets, mask):
        # * We compute the unreduced mean squared error loss
        mse_loss_fn = torch.nn.MSELoss(reduction="none")
        mse_losses = mse_loss_fn(predictions[:, :-1, ...], targets.squeeze(-2)[:, 1:, ...])

        # * We take the mean across the embedding dimension -> resulting in shape: (batch_size, sequence_length)
        mean_mse_losses = mse_losses.mean(dim=-1)

        # * We apply the mask for timesteps that were padded and compute the mean loss across all non-padded samples
        masked_mse_losses = mean_mse_losses * mask[:, 1:]
        mean_mse_loss = masked_mse_losses.sum() / mask[:, 1:].sum()

        return mean_mse_loss

    def custom_similarity_loss(self, predictions, targets, mask):
        # * We normalize embeddings to unit vectors along the embedding dimension -> results in shape: (batch_size, sequence_length)
        predictions_normalized = torch.nn.functional.normalize(predictions[:, :-1, ...], dim=-1)
        targets_normalized = torch.nn.functional.normalize(targets.squeeze(-2)[:, 1:, ...], dim=-1)

        # * We compute cosine similarity and loss
        cosine_similarity = (predictions_normalized * targets_normalized).sum(dim=-1)
        similarity_loss = 1 - cosine_similarity

        # * We apply the mask for timesteps that were padded and compute the mean loss across all non-padded samples
        masked_similarity_loss = similarity_loss * mask[:, 1:]
        mean_similarity_loss = masked_similarity_loss.sum() / mask[:, 1:].sum()

        return mean_similarity_loss

    def custom_two_hot_ce_loss(self, predicted_logits, targets):
        # * We convert targets into two-hot encodings
        two_hot_targets = self._two_hot_encode(targets, len(self.possible_reward_values))

        # * We convert the logits to probabilities using log-softmax
        log_probs = torch.nn.functional.log_softmax(predicted_logits, dim=1)

        # * We compute the loss over the class dimension and mask out padded tokens
        losses = -torch.sum(two_hot_targets * log_probs, dim=2)

        return losses

    def _two_hot_encode(self, targets, num_classes):
        seq_len, batch_size = targets.size()
        two_hot = torch.zeros(seq_len, batch_size, num_classes, device=targets.device)

        # * We map targets to indices/classes
        targets_indices = (targets * (num_classes - 1)).long()

        # * We set the main class to 1 and the neighboring classes to 1
        for t in range(seq_len):
            for i in range(batch_size):
                idx = targets_indices[t, i].item()

                two_hot[t, i, idx] = 1.0
                if idx > 0:
                    two_hot[t, i, idx - 1] = 1.0
                if idx < num_classes - 1:
                    two_hot[t, i, idx + 1] = 1.0

        return two_hot

    def _get_text_embeddings(self, input, use_token):
        if use_token:
            if isinstance(self.text_encoder, CustomTextEncoder):
                return self.project_language_embeddings(self.embed_text(input))
            return self.project_language_embeddings(input)
        # * If we mask out the full embeddings but still use them as a placeholder, we simply pool the embeddings to the required size
        return torch.nn.AvgPool1d(int(self.language_embedding_dims / self.hidden_size))(
            input.squeeze(-2)
        ).unsqueeze(-2)

    def _get_image_embeddings(self, input):
        if isinstance(self.image_encoder, CustomImageEncoder):
            return self.project_image_embeddings(self.embed_img_obss(input))
        return self.project_image_embeddings(input)

    def _find_nearest_reward(self, rewards_predictions, possible_reward_values):
        rewards_predictions_closest_match = torch.zeros_like(rewards_predictions)
        for i in range(rewards_predictions.shape[0]):
            for j in range(rewards_predictions.shape[1]):
                rewards_predictions_closest_match[i, j] = min(
                    possible_reward_values,
                    key=lambda x: abs(x - rewards_predictions[i, j]),
                )

        return rewards_predictions_closest_match
