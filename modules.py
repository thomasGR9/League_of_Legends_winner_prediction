import os
import sys
import time
from datetime import datetime
import json
import signal
import traceback

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.manifold import TSNE
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, roc_auc_score, roc_curve, precision_recall_curve, auc, f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, MinMaxScaler

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import Adam, AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import Dataset, DataLoader, Subset




def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def add_gaussian_noise(batch, variance):
    """
    Adds Gaussian noise to a tensor.
    """
    std_dev = variance ** 0.5
    noise = torch.randn_like(batch)
    return batch + (noise * std_dev)


def compute_sparsity_loss(activations, sparsity_type="kl", target_sparsity=0.05):
    """
    Computes sparsity loss on coding layer activations.
    """
    if sparsity_type == "l1":
        return torch.mean(torch.abs(activations))
    
    elif sparsity_type == "kl":
        avg_activation = torch.mean(activations, dim=0)
        eps = 1e-8
        kl_div = target_sparsity * torch.log((target_sparsity + eps) / (avg_activation + eps)) + \
                 (1 - target_sparsity) * torch.log((1 - target_sparsity + eps) / (1 - avg_activation + eps))
        return torch.sum(kl_div)
    
    else:
        raise ValueError(f"Unknown sparsity_type: {sparsity_type}. Use 'kl' or 'l1'.")


def train_model(
    # Dataloaders
    train_loader,
    val_loader,

    # Network
    encoder, 
    decoder,

    # Noise
    add_noise,
    noise_variance,

    # Loss calculation hyperparameters
    loss_type,
    use_sparsity_loss,
    sparsity_type,
    target_sparsity,
    reconstruction_weight,
    sparsity_weight,

    # Optimizer parameters
    optimizer_type='AdamW',
    learning_rate=1e-4,
    weight_decay=1e-6,

    scheduler_type='plateau', 
    scheduler_params=None,

    # Training parameters
    num_epochs=30,
    grad_clip_value=1.0,

    # Early stopping parameters
    early_stopping=True,
    patience=5,
    min_delta=0.001,

    # Checkpointing
    save_dir='./checkpoints',
    save_best_only=True,
    save_freq_epochs=1,
    auto_rescue=True,

    # Logging
    log_freq_batches=10,
    verbose=1,

    # Device
    device='cuda',

    # Used for continuing training from checkpoint
    optimizer=None, 
    scheduler=None,  
    continue_from_epoch=None,
    best_validation_criterio_loss_till_now=None,
):
    """
    Comprehensive training loop for encoder-decoder with tied weights.
    """
    if device == 'cuda' and not torch.cuda.is_available():
        print("WARNING: CUDA requested but not available. Falling back to CPU.")
        device = 'cpu'

    print(f"Using device: {device}")
    if device == 'cuda':
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    # Move both encoder and decoder to device
    encoder.to(device)
    decoder.to(device)

    # Create directory for checkpoints
    os.makedirs(save_dir, exist_ok=True)

    def make_json_serializable(obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, list):
            return [make_json_serializable(item) for item in obj]
        elif isinstance(obj, dict):
            return {key: make_json_serializable(value) for key, value in obj.items()}
        else:
            return obj

    def save_rescue_checkpoint(signal_received=None, frame=None):
        """Save a rescue checkpoint and exit gracefully if needed"""
        nonlocal epoch, batch_idx, best_val_loss
        try:
            rescue_path = os.path.join(save_dir, f"rescue_checkpoint_epoch_{epoch}_batch_{batch_idx}.pt")
            print(f"\n\n{'='*50}")
            if signal_received:
                print(f"Signal {signal_received} received. Saving rescue checkpoint...")
            else:
                print(f"Exception detected. Saving rescue checkpoint...")

            # Save current state (including decoder)
            save_checkpoint(
                rescue_path, encoder, decoder, optimizer, scheduler, epoch, best_val_loss,
                extra_info={'interrupted_at_batch': batch_idx, 'exception': traceback.format_exc()}
            )
            
            run_hyperparameters = {}
            run_hyperparameters['train_dataloader_batch_size'] = train_loader.batch_size
            run_hyperparameters['add_noise'] = add_noise
            run_hyperparameters['noise_variance'] = noise_variance

            n_parameters = count_parameters(encoder)
            decoder_only_params = sum(p.numel() for p in decoder.decoder_biases)
            run_hyperparameters['encoder_trainable_parameter_count'] = n_parameters
            run_hyperparameters['decoder_bias_parameter_count'] = decoder_only_params
            run_hyperparameters['total_trainable_parameter_count'] = n_parameters + decoder_only_params

            model_n_layers = len(encoder.linear_layers)
            run_hyperparameters['model_n_layers'] = model_n_layers

            model_hidden_dims = encoder.hidden_dims + [encoder.coding_layer_neurons]
            run_hyperparameters['model_hidden_dims'] = model_hidden_dims

            model_activation = encoder.activation_function
            run_hyperparameters['model_activation'] = model_activation

            model_final_activation = encoder.coding_layer_activation_function
            run_hyperparameters['model_final_activation'] = model_final_activation

            model_weight_init = encoder.weight_init 
            run_hyperparameters['model_weight_init'] = model_weight_init

            run_hyperparameters['decoder_activation'] = decoder.activation_function
            run_hyperparameters['decoder_output_activation'] = decoder.output_activation_function

            run_hyperparameters['loss_type'] = loss_type
            run_hyperparameters['use_sparsity_loss'] = use_sparsity_loss
            run_hyperparameters['sparsity_type'] = sparsity_type
            run_hyperparameters['target_sparsity'] = target_sparsity
            run_hyperparameters['reconstruction_weight'] = reconstruction_weight
            run_hyperparameters['sparsity_weight'] = sparsity_weight
            run_hyperparameters['grad_clip_value'] = grad_clip_value

            with open(os.path.join(save_dir, f"run_from_epochs_{start_epoch}_to_{epoch}.json"), "w") as f:
                serializable_run_hyperparameters = make_json_serializable(run_hyperparameters)
                json.dump(serializable_run_hyperparameters, f, indent=2)

            print(f"Rescue checkpoint saved to: {rescue_path}")
            print(f"You can resume training from this checkpoint later.")
            print(f"{'='*50}\n")

            if signal_received:
                sys.exit(0)

        except Exception as e:
            print(f"Failed to save rescue checkpoint: {e}")

    epoch = 0 if continue_from_epoch is None else continue_from_epoch
    batch_idx = 0

    if auto_rescue:
        signal.signal(signal.SIGINT, save_rescue_checkpoint)
        signal.signal(signal.SIGTERM, save_rescue_checkpoint)

    train_batches = len(train_loader)
    val_batches = len(val_loader)

    # Create parameter lists - include BOTH encoder params AND decoder biases
    all_params = []

    # Encoder parameters
    for name, param in encoder.named_parameters():
        all_params.append(param)

    # Decoder bias parameters (the only trainable params in decoder that aren't shared)
    for bias in decoder.decoder_biases:
        all_params.append(bias)

    if optimizer is None:
        if optimizer_type == 'Adam':
            print(f"Initializing new Adam optimizer with learning rate: {learning_rate}")
            optimizer = Adam(all_params, lr=learning_rate)
        elif optimizer_type == 'AdamW':
            print(f"Initializing new AdamW optimizer with learning rate: {learning_rate}, and weight decay {weight_decay}")
            optimizer = AdamW(all_params, lr=learning_rate, weight_decay=weight_decay)
        else:
            raise ValueError(f"Unsupported optimizer_type: {optimizer_type}")

    if scheduler is None:
        print(f"Initializing new scheduler: {scheduler_type} with params: {scheduler_params}")
        if scheduler_type == 'plateau':
            scheduler_params = scheduler_params or {'mode': 'min', 'factor': 0.1, 'patience': 5, 'verbose': verbose > 0}
            scheduler = ReduceLROnPlateau(optimizer, **scheduler_params)
        else:
            raise ValueError(f"Unsupported scheduler_type: {scheduler_type}")

    if (optimizer is not None) and (learning_rate != optimizer.param_groups[0]['lr']):
        optimizer.param_groups[0]['lr'] = learning_rate
        print(f"Manually resetting loaded optimizer's learning rate to {optimizer.param_groups[0]['lr']}")

    if (optimizer is not None) and (weight_decay != optimizer.param_groups[0].get('weight_decay', 0)):
        optimizer.param_groups[0]['weight_decay'] = weight_decay
        print(f"Manually resetting loaded optimizer's weight decay to {optimizer.param_groups[0]['weight_decay']}")

    # Initialize early stopping variables
    best_val_loss = float('inf')
    if best_validation_criterio_loss_till_now is not None:
        best_val_loss = best_validation_criterio_loss_till_now
    patience_counter = 0

    # Define forward pass function
    def forward_pass(
        encoder,
        decoder,
        batch,
        add_noise: bool = False,
        noise_variance: float = 0.1,
        loss_type: str = "mse",
        use_sparsity_loss: bool = False,
        sparsity_type: str = "kl",
        target_sparsity: float = 0.05,
        reconstruction_weight: float = 1.0,
        sparsity_weight: float = 0.001
    ):
        """Forward pass through autoencoder with reconstruction and sparsity loss."""
        clean_batch = batch

        if add_noise:
            encoder_input = add_gaussian_noise(batch, noise_variance)
        else:
            encoder_input = batch

        coding_activations = encoder(encoder_input)
        reconstruction = decoder(coding_activations)

        if loss_type == "mse":
            reconstruction_loss = F.mse_loss(reconstruction, clean_batch)
        elif loss_type == "mae":
            reconstruction_loss = F.l1_loss(reconstruction, clean_batch)
        else:
            raise ValueError(f"Unknown loss_type: {loss_type}. Use 'mse' or 'mae'.")

        if use_sparsity_loss:
            sparsity_loss = compute_sparsity_loss(
                coding_activations, 
                sparsity_type=sparsity_type,
                target_sparsity=target_sparsity
            )
            total_loss = reconstruction_weight * reconstruction_loss + sparsity_weight * sparsity_loss
            losses_dict = {
                "total_loss": total_loss.item(),
                "reconstruction_loss": reconstruction_loss.item(),
                "sparsity_loss": sparsity_loss.item(),
                "avg_activation": torch.mean(coding_activations).item()
            }
        else:
            total_loss = reconstruction_loss
            losses_dict = {
                "total_loss": total_loss.item(),
                "reconstruction_loss": reconstruction_loss.item(),
                "avg_activation": torch.mean(coding_activations).item()
            }

        return total_loss, losses_dict

    # Training loop
    start_epoch = 0
    if continue_from_epoch is not None:
        start_epoch = continue_from_epoch

    try:
        for epoch in range(start_epoch, start_epoch + num_epochs):
            epoch_metrics = {}
            epoch_start_time = time.time()

            # Set models to training mode
            encoder.train()
            decoder.train()

            # Initialize metrics
            train_total_loss_ = 0.0
            train_reconstruction_loss_ = 0.0
            train_avg_activation_ = 0.0
            if use_sparsity_loss:
                train_sparsity_loss_ = 0.0

            mean_grad_norm_ = 0.0
            percentage_of_batches_clipped_in_epoch = 0.0
            batch_count = 0

            if verbose > 0:
                print(f"\n{'='*20} Epoch {epoch}/{start_epoch + num_epochs - 1} {'='*20}")

            # Training loop
            for batch_idx, batch in enumerate(train_loader):
                # Move batch to device
                batch = batch.to(device)

                optimizer.zero_grad()

                total_loss_, losses = forward_pass(
                    encoder=encoder,
                    decoder=decoder,
                    batch=batch,
                    add_noise=add_noise,
                    noise_variance=noise_variance,
                    loss_type=loss_type,
                    use_sparsity_loss=use_sparsity_loss,
                    sparsity_type=sparsity_type,
                    target_sparsity=target_sparsity,
                    reconstruction_weight=reconstruction_weight,
                    sparsity_weight=sparsity_weight
                )

                if torch.isnan(total_loss_) or torch.isinf(total_loss_):
                    print(f"Invalid total_loss_ value: {total_loss_.item()}, skipping batch")
                    continue

                total_loss_.backward()

                # Check gradients for encoder
                for name, param in encoder.named_parameters():
                    if param.grad is not None:
                        if torch.isnan(param.grad).any():
                            print(f"NaN gradients detected in encoder {name}")
                            param.grad[torch.isnan(param.grad)] = 0.0
                        if torch.isinf(param.grad).any():
                            print(f"Inf gradients detected in encoder {name}")
                            param.grad[torch.isinf(param.grad)] = 0.0
                        if verbose > 1:
                            grad_norm_print = param.grad.norm().item()
                            if grad_norm_print > 10.0:
                                print(f"High gradient norm in encoder {name}: {grad_norm_print}")
                            if grad_norm_print < 0.00001:
                                print(f"Low gradient norm in encoder {name}: {grad_norm_print}")

                # Check gradients for decoder biases
                for i, bias in enumerate(decoder.decoder_biases):
                    if bias.grad is not None:
                        if torch.isnan(bias.grad).any():
                            print(f"NaN gradients detected in decoder bias {i}")
                            bias.grad[torch.isnan(bias.grad)] = 0.0
                        if torch.isinf(bias.grad).any():
                            print(f"Inf gradients detected in decoder bias {i}")
                            bias.grad[torch.isinf(bias.grad)] = 0.0

                # Gradient clipping
                if grad_clip_value is not None:
                    grad_norm = torch.nn.utils.clip_grad_norm_(all_params, grad_clip_value)
                    if grad_norm > grad_clip_value:
                        percentage_of_batches_clipped_in_epoch += 1.0
                        if verbose > 1:
                            print(f"Grad clipping activated, grad_norm before clipping: {grad_norm}")

                optimizer.step()

                if grad_clip_value is not None:
                    mean_grad_norm_ += grad_norm.item()

                train_total_loss_ += losses['total_loss']
                train_reconstruction_loss_ += losses['reconstruction_loss']
                train_avg_activation_ += losses['avg_activation']
                if use_sparsity_loss:
                    train_sparsity_loss_ += losses['sparsity_loss']
                batch_count += 1

                if verbose > 0 and batch_idx % log_freq_batches == 0:
                    log_msg = f"Batch {batch_idx}/{train_batches} - Total Loss: {losses['total_loss']:.4f} - Reconstruction: {losses['reconstruction_loss']:.4f} - Avg activation: {losses['avg_activation']:.4f}"
                    if use_sparsity_loss:
                        log_msg += f" - Sparsity: {losses['sparsity_loss']:.4f}"
                    print(log_msg)
                    if grad_clip_value is not None:
                        print(f"Grad norm of batch: {grad_norm.item():.4f}\n")

            # Calculate epoch metrics
            mean_grad_norm_ /= max(1, batch_count)
            train_total_loss_ /= max(1, batch_count)
            train_reconstruction_loss_ /= max(1, batch_count)
            train_avg_activation_ /= max(1, batch_count)
            if use_sparsity_loss:
                train_sparsity_loss_ /= max(1, batch_count)
            percentage_of_batches_clipped_in_epoch /= max(1, batch_count)

            # Validation phase
            val_total_loss_ = 0.0
            val_reconstruction_loss_ = 0.0
            val_avg_activation_ = 0.0
            if use_sparsity_loss:
                val_sparsity_loss_ = 0.0
            val_batch_count = 0

            # Set models to evaluation mode
            encoder.eval()
            decoder.eval()

            epoch_saving_path = os.path.join(save_dir, f"epoch_{epoch}")
            os.makedirs(epoch_saving_path, exist_ok=True)

            print("Beginning validation phase")
            with torch.no_grad():
                for batch_idx, batch in enumerate(val_loader):
                    # Move batch to device
                    batch = batch.to(device)

                    total_loss_, losses = forward_pass(
                        encoder=encoder,
                        decoder=decoder,
                        batch=batch,
                        add_noise=add_noise,
                        noise_variance=noise_variance,
                        loss_type=loss_type,
                        use_sparsity_loss=use_sparsity_loss,
                        sparsity_type=sparsity_type,
                        target_sparsity=target_sparsity,
                        reconstruction_weight=reconstruction_weight,
                        sparsity_weight=sparsity_weight
                    )

                    if total_loss_ is not None:
                        val_total_loss_ += losses['total_loss']
                        val_reconstruction_loss_ += losses['reconstruction_loss']
                        val_avg_activation_ += losses['avg_activation']
                        if use_sparsity_loss:
                            val_sparsity_loss_ += losses['sparsity_loss']
                        if verbose > 0 and batch_idx % log_freq_batches == 0:
                            log_msg = f"Val Batch {batch_idx}/{val_batches} - Total Loss: {losses['total_loss']:.4f} - Reconstruction: {losses['reconstruction_loss']:.4f} - Avg activation: {losses['avg_activation']:.4f}"
                            print(log_msg)

                    val_batch_count += 1

            # Calculate validation metrics
            val_total_loss_ /= max(1, val_batch_count)
            val_reconstruction_loss_ /= max(1, val_batch_count)
            val_avg_activation_ /= max(1, val_batch_count)
            if use_sparsity_loss:
                val_sparsity_loss_ /= max(1, val_batch_count)

            # Update epoch_metrics
            epoch_metrics['epoch'] = epoch
            epoch_metrics['percentage_of_batches_clipped_in_epoch'] = percentage_of_batches_clipped_in_epoch * 100
            epoch_metrics['mean_grad_norm_'] = mean_grad_norm_

            epoch_metrics['train_total_loss_'] = train_total_loss_
            epoch_metrics['train_reconstruction_loss_'] = train_reconstruction_loss_
            epoch_metrics['train_avg_activation_'] = train_avg_activation_
            if use_sparsity_loss:
                epoch_metrics['train_sparsity_loss_'] = train_sparsity_loss_

            epoch_metrics['val_total_loss_'] = val_total_loss_
            epoch_metrics['val_reconstruction_loss_'] = val_reconstruction_loss_
            epoch_metrics['val_avg_activation_'] = val_avg_activation_
            if use_sparsity_loss:
                epoch_metrics['val_sparsity_loss_'] = val_sparsity_loss_

            current_lr = optimizer.param_groups[0]['lr']
            epoch_metrics['learning_rates'] = current_lr

            validation_criterio = val_total_loss_
            epoch_metrics['validation_criterio'] = validation_criterio

            if validation_criterio < best_val_loss - min_delta:
                best_val_loss = validation_criterio
                epoch_metrics['best_validation_criterio_loss_till_now'] = validation_criterio
                print(f"Found best validation criterio loss till now: {validation_criterio:.4f}, on epoch {epoch}")

                best_model_path = os.path.join(save_dir, "best_model.pt")
                save_checkpoint(best_model_path, encoder, decoder, optimizer, scheduler, epoch, best_val_loss)
                if verbose > 0:
                    print(f"New best model saved with val_loss: {best_val_loss:.4f}")

                patience_counter = 0
            else:
                epoch_metrics['best_validation_criterio_loss_till_now'] = best_val_loss
                if early_stopping:
                    patience_counter += 1
                    if verbose > 0:
                        print(f"Early stopping patience: {patience_counter}/{patience}")

            with open(os.path.join(epoch_saving_path, "epoch_metrics.json"), "w") as f:
                serializable_epoch_metrics = make_json_serializable(epoch_metrics)
                json.dump(serializable_epoch_metrics, f, indent=2)

            if scheduler is not None:
                if scheduler_type == 'plateau':
                    scheduler.step(validation_criterio)
                else:
                    scheduler.step()

            epoch_time = time.time() - epoch_start_time

            if verbose > 0:
                print(f"\nEpoch {epoch}/{start_epoch + num_epochs - 1} completed in {epoch_time:.2f}s")
                print(f"Percentage of batches clipped: {percentage_of_batches_clipped_in_epoch * 100:.1f}%")
                if grad_clip_value is not None:
                    print(f"Mean grad norm: {mean_grad_norm_:.4f}")

                print(f"Mean train loss: {train_total_loss_:.4f}")
                print(f"Mean train reconstruction loss: {train_reconstruction_loss_:.4f}")
                print(f"Mean train average activation: {train_avg_activation_:.4f}")
                if use_sparsity_loss:
                    print(f"Mean train sparsity loss: {train_sparsity_loss_:.4f}")

                print(f"Mean val loss: {val_total_loss_:.4f}")
                print(f"Mean val reconstruction loss: {val_reconstruction_loss_:.4f}")
                print(f"Mean val average activation: {val_avg_activation_:.4f}")
                if use_sparsity_loss:
                    print(f"Mean val sparsity loss: {val_sparsity_loss_:.4f}")

                print(f"Validation criterio: {validation_criterio:.4f}")
                print(f"Learning Rate: {current_lr:.6f}")

            if (epoch) % save_freq_epochs == 0:
                if not save_best_only:
                    checkpoint_path = os.path.join(save_dir, f"checkpoint_epoch_{epoch}.pt")
                    save_checkpoint(checkpoint_path, encoder, decoder, optimizer, scheduler, epoch, best_val_loss)
                    if verbose > 0:
                        print(f"Checkpoint saved to {checkpoint_path}")

            if early_stopping and patience_counter >= patience:
                if verbose > 0:
                    print(f"Early stopping triggered in epoch: {epoch}")
                break

        # Save run hyperparameters
        run_hyperparameters = {}
        run_hyperparameters['train_dataloader_batch_size'] = train_loader.batch_size
        run_hyperparameters['add_noise'] = add_noise
        run_hyperparameters['noise_variance'] = noise_variance

        n_parameters = count_parameters(encoder)
        decoder_only_params = sum(p.numel() for p in decoder.decoder_biases)
        run_hyperparameters['encoder_trainable_parameter_count'] = n_parameters
        run_hyperparameters['decoder_bias_parameter_count'] = decoder_only_params
        run_hyperparameters['total_trainable_parameter_count'] = n_parameters + decoder_only_params

        model_n_layers = len(encoder.linear_layers)
        run_hyperparameters['model_n_layers'] = model_n_layers

        model_hidden_dims = encoder.hidden_dims + [encoder.coding_layer_neurons]
        run_hyperparameters['model_hidden_dims'] = model_hidden_dims

        run_hyperparameters['model_activation'] = encoder.activation_function
        run_hyperparameters['model_final_activation'] = encoder.coding_layer_activation_function
        run_hyperparameters['model_weight_init'] = encoder.weight_init

        run_hyperparameters['decoder_activation'] = decoder.activation_function
        run_hyperparameters['decoder_output_activation'] = decoder.output_activation_function

        run_hyperparameters['loss_type'] = loss_type
        run_hyperparameters['use_sparsity_loss'] = use_sparsity_loss
        run_hyperparameters['sparsity_type'] = sparsity_type
        run_hyperparameters['target_sparsity'] = target_sparsity
        run_hyperparameters['reconstruction_weight'] = reconstruction_weight
        run_hyperparameters['sparsity_weight'] = sparsity_weight
        run_hyperparameters['grad_clip_value'] = grad_clip_value

        with open(os.path.join(save_dir, f"run_from_epochs_{start_epoch}_to_{epoch + 1}.json"), "w") as f:
            serializable_run_hyperparameters = make_json_serializable(run_hyperparameters)
            json.dump(serializable_run_hyperparameters, f, indent=2)

    except Exception as e:
        if auto_rescue:
            print(f"\nTraining interrupted by exception: {e}")
            save_rescue_checkpoint()
        raise

    finally:
        try:
            if 'epoch' in locals():
                final_path = os.path.join(save_dir, f"checkpoint_epoch_{epoch}.pt")
                save_checkpoint(final_path, encoder, decoder, optimizer, scheduler, epoch, best_val_loss)
                if verbose > 0:
                    print(f"\nFinal state saved to {final_path}")
            else:
                print("Exception before epoch loop began")
        except Exception as e:
            print(f"Failed to save final checkpoint: {e}")

    if verbose > 0:
        print("\nTraining completed!")
        print(f"Best validation loss: {best_val_loss:.4f}")

    return


def save_checkpoint(path, encoder, decoder, optimizer, scheduler, epoch, best_val_loss, extra_info=None):
    """Save a checkpoint with all model states and training information."""
    state_dict = {
        'epoch': epoch,
        'encoder': encoder.state_dict(),
        'decoder': decoder.state_dict(),  # Saves decoder biases
        'optimizer': optimizer.state_dict(),
        'timestamp': datetime.now().isoformat()
    }

    if extra_info is not None:
        state_dict['extra_info'] = extra_info

    if scheduler is not None:
        state_dict['scheduler'] = scheduler.state_dict()

    if best_val_loss is not None:
        state_dict['best_val_loss'] = best_val_loss

    torch.save(state_dict, path)


def load_checkpoint(path, encoder, decoder, device, optimizer=None, scheduler=None):
    """Load a checkpoint into models and training state."""
    checkpoint = torch.load(path, map_location=device)

    # Load encoder
    if 'encoder' in checkpoint:
        try:
            encoder.load_state_dict(checkpoint['encoder'])
            print(f"Successfully loaded encoder")
        except Exception as e:
            print(f"Failed to load encoder: {e}")
    # Backward compatibility: try 'model' key if 'encoder' not found
    elif 'model' in checkpoint:
        try:
            encoder.load_state_dict(checkpoint['model'])
            print(f"Successfully loaded encoder from 'model' key (legacy format)")
        except Exception as e:
            print(f"Failed to load encoder: {e}")

    # Load decoder (biases)
    if 'decoder' in checkpoint:
        try:
            decoder.load_state_dict(checkpoint['decoder'])
            print(f"Successfully loaded decoder")
        except Exception as e:
            print(f"Failed to load decoder: {e}")
    else:
        print("Warning: No decoder state found in checkpoint. Decoder biases will be initialized to zeros.")

    # Load optimizer if provided
    if optimizer is not None and 'optimizer' in checkpoint:
        optimizer.load_state_dict(checkpoint['optimizer'])
        print(f"Successfully loaded optimizer, beginning with learning rate {optimizer.param_groups[0]['lr']}")

    # Load scheduler if provided
    if scheduler is not None and 'scheduler' in checkpoint:
        scheduler.load_state_dict(checkpoint['scheduler'])
        print(f"Successfully loaded scheduler")

    return (
        checkpoint.get('epoch', -1),
        checkpoint.get('extra_info', None),
        checkpoint.get('best_val_loss', None)
    )


def resume_training_from_checkpoint(
    # Checkpoint to resume from
    checkpoint_path,

    # Dataloaders
    train_loader,
    val_loader,

    # Network
    encoder, 
    decoder,

    # Noise
    add_noise,
    noise_variance,

    # Loss calculation hyperparameters
    loss_type,
    use_sparsity_loss,
    sparsity_type,
    target_sparsity,
    reconstruction_weight,
    sparsity_weight,

    # Resume mode selection
    load_scheduler_and_optimizer=False,

    # Optimizer parameters
    learning_rate=None,
    weight_decay=None,
    optimizer_type='AdamW',

    # Scheduler parameters  
    scheduler_type='plateau',
    scheduler_params=None,
    reset_scheduler_patience=False,

    # Training parameters
    num_epochs=30,
    grad_clip_value=3.0,

    # Early stopping parameters
    early_stopping=False,
    patience=20,
    min_delta=0.001,

    # Checkpointing
    save_dir='./checkpoints',
    save_best_only=False,
    save_freq_epochs=2,
    auto_rescue=True,

    # Logging
    log_freq_batches=50,
    verbose=2,

    # Device
    device='cuda'
):
    """Resume training from a checkpoint."""
    
    if load_scheduler_and_optimizer:
        # Create parameter list for optimizer
        all_params = []
        for name, param in encoder.named_parameters():
            all_params.append(param)
        for bias in decoder.decoder_biases:
            all_params.append(bias)

        if optimizer_type == 'Adam':
            temp_optimizer = Adam(all_params)
        elif optimizer_type == 'AdamW':
            temp_optimizer = AdamW(all_params, weight_decay=weight_decay if weight_decay else 0)

        temp_scheduler = ReduceLROnPlateau(temp_optimizer, mode='min', factor=0.1, patience=5, verbose=True)

        # Load checkpoint
        epoch, extra_info, best_val_loss = load_checkpoint(
            checkpoint_path, encoder, decoder, device, temp_optimizer, temp_scheduler
        )

        # Override scheduler params if specified
        if scheduler_params is not None:
            print(f"Overriding scheduler params: {scheduler_params}")
            for key, value in scheduler_params.items():
                if hasattr(temp_scheduler, key):
                    setattr(temp_scheduler, key, value)
                    print(f"  {key}: {getattr(temp_scheduler, key)} -> {value}")
                else:
                    print(f"  Warning: scheduler has no attribute '{key}'")
        else:
            if hasattr(temp_scheduler, 'patience'):
                print("Using loaded scheduler")
                print(f"  factor: {temp_scheduler.factor}")
                print(f"  mode: {temp_scheduler.mode}")
                print(f"  threshold: {temp_scheduler.threshold}")
                print(f"  cooldown: {temp_scheduler.cooldown}")
                print(f"  best: {temp_scheduler.best}")

        if reset_scheduler_patience:
            temp_scheduler.num_bad_epochs = 0
            temp_scheduler.cooldown_counter = 0
            print(f"Reset scheduler patience counter. Will wait full {temp_scheduler.patience} epochs before reducing LR.")
        else:
            if temp_scheduler.cooldown_counter > 0:
                print(f"Scheduler in cooldown mode: {temp_scheduler.cooldown_counter} epochs remaining")
            elif temp_scheduler.num_bad_epochs >= temp_scheduler.patience:
                print(f"Scheduler ready to reduce LR on next bad epoch")
            else:
                remaining_epochs = temp_scheduler.patience - temp_scheduler.num_bad_epochs
                print(f"Scheduler: {temp_scheduler.num_bad_epochs}/{temp_scheduler.patience} bad epochs. Will reduce LR after {remaining_epochs} more bad epochs.")

    else:
        epoch, extra_info, best_val_loss = load_checkpoint(
            checkpoint_path, encoder, decoder, device, None, None
        )

    if extra_info and 'interrupted_at_batch' in extra_info:
        continue_from_epoch = epoch
        print(f"Resuming incomplete epoch {epoch}")
        if 'exception' in extra_info:
            print(f"Previous training was interrupted by exception:\n{extra_info['exception']}")
    else:
        continue_from_epoch = epoch + 1
        print(f"Epoch {epoch} was completed, starting from epoch {epoch + 1}")

    if learning_rate is None:
        if load_scheduler_and_optimizer:
            learning_rate = temp_optimizer.param_groups[0]['lr']
            print(f"Using learning rate from checkpoint: {learning_rate}")
        else:
            print("When load_scheduler_and_optimizer=False you should set Learning Rate")
            sys.exit(1)

    if weight_decay is None:
        if load_scheduler_and_optimizer:
            weight_decay = temp_optimizer.param_groups[0].get('weight_decay', 0)
            print(f"Using weight decay from checkpoint: {weight_decay}")
        else:
            print("When load_scheduler_and_optimizer=False you should set Weight Decay")
            sys.exit(1)

    print(f"Training for {num_epochs} additional epochs (epochs {continue_from_epoch} to {continue_from_epoch + num_epochs - 1})")

    if load_scheduler_and_optimizer:
        return train_model(
            train_loader=train_loader,
            val_loader=val_loader,
            encoder=encoder, 
            decoder=decoder,
            add_noise=add_noise,
            noise_variance=noise_variance,
            loss_type=loss_type,
            use_sparsity_loss=use_sparsity_loss,
            sparsity_type=sparsity_type,
            target_sparsity=target_sparsity,
            reconstruction_weight=reconstruction_weight,
            sparsity_weight=sparsity_weight,
            learning_rate=learning_rate,
            weight_decay=weight_decay,
            optimizer=temp_optimizer,
            optimizer_type=optimizer_type,
            scheduler=temp_scheduler,
            scheduler_type=scheduler_type,
            scheduler_params=scheduler_params,
            num_epochs=num_epochs,
            grad_clip_value=grad_clip_value,
            continue_from_epoch=continue_from_epoch,
            best_validation_criterio_loss_till_now=best_val_loss,
            early_stopping=early_stopping,
            patience=patience,
            min_delta=min_delta,
            save_dir=save_dir,
            save_best_only=save_best_only,
            save_freq_epochs=save_freq_epochs,
            auto_rescue=auto_rescue,
            log_freq_batches=log_freq_batches,
            verbose=verbose,
            device=device,
        )
    else:
        return train_model(
            train_loader=train_loader,
            val_loader=val_loader,
            encoder=encoder, 
            decoder=decoder,
            add_noise=add_noise,
            noise_variance=noise_variance,
            loss_type=loss_type,
            use_sparsity_loss=use_sparsity_loss,
            sparsity_type=sparsity_type,
            target_sparsity=target_sparsity,
            reconstruction_weight=reconstruction_weight,
            sparsity_weight=sparsity_weight,
            learning_rate=learning_rate,
            weight_decay=weight_decay,
            optimizer=None,
            optimizer_type=optimizer_type,
            scheduler=None,
            scheduler_type=scheduler_type,
            scheduler_params=scheduler_params,
            num_epochs=num_epochs,
            grad_clip_value=grad_clip_value,
            continue_from_epoch=continue_from_epoch,
            best_validation_criterio_loss_till_now=best_val_loss,
            early_stopping=early_stopping,
            patience=patience,
            min_delta=min_delta,
            save_dir=save_dir,
            save_best_only=save_best_only,
            save_freq_epochs=save_freq_epochs,
            auto_rescue=auto_rescue,
            log_freq_batches=log_freq_batches,
            verbose=verbose,
            device=device,
        )
    



def visualize_epoch_metrics(save_dir_path, metrics_to_plot, metric_goals=None, plot_on_same_graph=False, verbose=False, specific_epochs=None):
    """
    Visualizes selected metrics from epoch directories.

    Args:
        save_dir_path (str): Path to the main directory containing 'epoch_n' subdirectories.
        metrics_to_plot (list of str): List of metric names to visualize.
        metric_goals (dict, optional): Dict mapping metric names to 'highest' or 'lowest'.
                                       Determines whether the verbose print shows the max or min value.
                                       Defaults to 'lowest' if not specified.
        plot_on_same_graph (bool): If True, group related metrics (train/val variants) on the same plot.
        verbose (bool): If True, prints summary statistics for each metric.
        specific_epochs (list or None): List with 2n values specifying epoch ranges to plot. 
                                        Last item can be "last". If None, plots all epochs.
    """
    if metric_goals is None:
        metric_goals = {}

    # --- Deduplicate metrics_to_plot to prevent "x and y shape mismatch" errors ---
    # Preserves order while removing duplicates
    metrics_to_plot = list(dict.fromkeys(metrics_to_plot))

    # --- Collect all epoch directories ---
    epoch_dirs = sorted(
        [d for d in os.listdir(save_dir_path) if d.startswith("epoch_")],
        key=lambda x: int(x.split("_")[1])
    )

    # --- Collect data ---
    metrics_data = {metric: [] for metric in metrics_to_plot}
    epochs = []

    for d in epoch_dirs:
        epoch_path = os.path.join(save_dir_path, d, "epoch_metrics.json")
        if not os.path.isfile(epoch_path):
            print(f"⚠️ Skipping {d} (no epoch_metrics.json found)")
            continue

        with open(epoch_path, "r") as f:
            data = json.load(f)

        epoch_num = data.get("epoch", int(d.split("_")[1]))
        epochs.append(epoch_num)

        for metric in metrics_to_plot:
            metrics_data[metric].append(data.get(metric, None))

    # --- Verbose logging of statistics ---
    if verbose:
        print("\n📊 Metric summaries:")
        for metric in metrics_to_plot:
            values = [v for v in metrics_data[metric] if v is not None]
            if not values:
                print(f"  ⚠️ Metric {metric} has no valid values.")
                continue

            # Determine goal: 'lowest' (default) or 'highest'
            goal = metric_goals.get(metric, "lowest").lower()
            
            # Calculate stats based on goal
            if goal == "highest":
                best_val = max(values)
                descriptor = "Highest value"
            else:
                best_val = min(values)
                descriptor = "Lowest value" # Renamed from 'loss' to 'value' to be generic

            # Find the epoch corresponding to the best value (first occurrence)
            # Note: We align with original 'metrics_data' list which might have Nones, 
            # so we look up the index carefully or assume 1-to-1 mapping with epochs if no Nones were skipped in between.
            # Safer way: map value back to index in the full list
            try:
                best_index = metrics_data[metric].index(best_val)
                best_epoch = epochs[best_index]
            except ValueError:
                best_epoch = "Unknown"

            last_5 = values[-5:] if len(values) >= 5 else values
            
            print(
                f"  {descriptor} of metric '{metric}' recorded in epoch {best_epoch} "
                f"with the value: {best_val:.4f}, "
                f"the values of the last 5 epochs are: {[f'{v:.4f}' for v in last_5]}"
            )

    # --- Filter epochs for plotting if specific_epochs is provided ---
    if specific_epochs is not None:
        plot_mask = [False] * len(epochs)
        for i in range(0, len(specific_epochs), 2):
            start = specific_epochs[i]
            end = specific_epochs[i + 1]
            if end == "last":
                end = epochs[-1]
            for idx, epoch in enumerate(epochs):
                if start <= epoch <= end:
                    plot_mask[idx] = True
        
        epochs_to_plot = [e for e, mask in zip(epochs, plot_mask) if mask]
        metrics_to_plot_data = {
            metric: [v for v, mask in zip(values, plot_mask) if mask]
            for metric, values in metrics_data.items()
        }
    else:
        epochs_to_plot = epochs
        metrics_to_plot_data = metrics_data

    # --- Color scheme ---
    data_colors = {
        "train": "tab:blue",
        "val": "tab:orange",
        "val_high_energy": "tab:green",
        "val_training_set": "tab:red",
        "other": "tab:gray"
    }

    # --- Helper: identify data prefix ---
    def split_metric_name(metric):
        m = metric.rstrip("_")
        prefix = "other"
        core = m
        if m.startswith("train_"):
            prefix = "train"
            core = m[len("train_"):]
        elif m.startswith("val_"):
            core = m[len("val_"):]
            if "_high_energy" in core:
                prefix = "val_high_energy"
                core = core.replace("_high_energy", "")
            elif "_training_set" in core:
                prefix = "val_training_set"
                core = core.replace("_training_set", "")
            else:
                prefix = "val"
        core = core.rstrip("_")
        return prefix, core

    # --- Plotting ---
    if plot_on_same_graph:
        grouped = {}
        for metric in metrics_to_plot:
            prefix, core = split_metric_name(metric)
            grouped.setdefault(core, {})[prefix] = metric

        for core_metric, variants in grouped.items():
            plt.figure(figsize=(8, 5))
            for prefix, metric in variants.items():
                plt.plot(
                    epochs_to_plot,
                    metrics_to_plot_data[metric],
                    marker='o',
                    label=metric,
                    color=data_colors.get(prefix, None)
                )
            plt.title(f"{core_metric.replace('_', ' ').title()}")
            plt.xlabel("Epoch")
            plt.ylabel(core_metric)
            plt.grid(True, linestyle="--", alpha=0.6)
            plt.legend()
            plt.tight_layout()
            plt.show()
    else:
        for metric in metrics_to_plot:
            prefix, _ = split_metric_name(metric)
            plt.figure(figsize=(8, 5))
            plt.plot(
                epochs_to_plot,
                metrics_to_plot_data[metric],
                marker='o',
                label=metric,
                color=data_colors.get(prefix, None)
            )
            plt.title(f"{metric.replace('_', ' ').title()} over epochs")
            plt.xlabel("Epoch")
            plt.ylabel(metric)
            plt.grid(True, linestyle="--", alpha=0.6)
            plt.legend()
            plt.tight_layout()
            plt.show()



class Encoder(nn.Module):
    def __init__(
        self,
        input_dims: int,
        hidden_dims: list,
        coding_layer_neurons: int,
        activation_function: str = "relu",
        coding_layer_activation_function: str = "relu",
        weight_init: str = "xavier_uniform"
    ):
        super(Encoder, self).__init__()
        
        self.input_dims = input_dims
        self.hidden_dims = hidden_dims
        self.coding_layer_neurons = coding_layer_neurons
        self.activation_function = activation_function
        self.coding_layer_activation_function = coding_layer_activation_function
        self.weight_init = weight_init
        
        # Store linear layers separately for easy access by decoder
        self.linear_layers = nn.ModuleList()
        self.activations = nn.ModuleList()
        
        prev_dim = input_dims
        
        # Hidden layers
        for hidden_dim in hidden_dims:
            self.linear_layers.append(nn.Linear(prev_dim, hidden_dim))
            self.activations.append(self._get_activation(activation_function))
            prev_dim = hidden_dim
        
        # Coding layer (final layer)
        self.linear_layers.append(nn.Linear(prev_dim, coding_layer_neurons))
        self.activations.append(self._get_activation(coding_layer_activation_function))
        
        # Apply weight initialization
        self._initialize_weights()
    
    def _get_activation(self, activation_name: str) -> nn.Module:
        """Returns the activation function module based on the string name."""
        activations = {
            "relu": nn.ReLU(),
            "leaky_relu": nn.LeakyReLU(),
            "elu": nn.ELU(),
            "selu": nn.SELU(),
            "gelu": nn.GELU(),
            "tanh": nn.Tanh(),
            "sigmoid": nn.Sigmoid(),
            "softmax": nn.Softmax(dim=-1),
            "softplus": nn.Softplus(),
            "none": nn.Identity(),
            "identity": nn.Identity()
        }
        
        activation_name = activation_name.lower()
        if activation_name not in activations:
            raise ValueError(
                f"Unknown activation function: {activation_name}. "
                f"Available options: {list(activations.keys())}"
            )
        return activations[activation_name]
    
    def _initialize_weights(self):
        """Applies the specified weight initialization to all linear layers."""
        init_methods = {
            "xavier_uniform": nn.init.xavier_uniform_,
            "xavier_normal": nn.init.xavier_normal_,
            "kaiming_uniform": lambda w: nn.init.kaiming_uniform_(w, nonlinearity='relu'),
            "kaiming_normal": lambda w: nn.init.kaiming_normal_(w, nonlinearity='relu'),
            "orthogonal": nn.init.orthogonal_,
            "uniform": nn.init.uniform_,
            "normal": nn.init.normal_,
            "zeros": nn.init.zeros_,
            "ones": nn.init.ones_
        }
        
        weight_init = self.weight_init.lower()
        if weight_init not in init_methods:
            raise ValueError(
                f"Unknown weight initialization: {weight_init}. "
                f"Available options: {list(init_methods.keys())}"
            )
        
        init_fn = init_methods[weight_init]
        
        for layer in self.linear_layers:
            init_fn(layer.weight)
            if layer.bias is not None:
                nn.init.zeros_(layer.bias)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for linear, activation in zip(self.linear_layers, self.activations):
            x = activation(linear(x))
        return x
    
    def __repr__(self):
        return (
            f"Encoder(\n"
            f"  input_dims={self.input_dims},\n"
            f"  hidden_dims={self.hidden_dims},\n"
            f"  coding_layer_neurons={self.coding_layer_neurons},\n"
            f"  activation_function='{self.activation_function}',\n"
            f"  coding_layer_activation_function='{self.coding_layer_activation_function}',\n"
            f"  weight_init='{self.weight_init}'\n"
            f")"
        )
    



class TiedDecoder(nn.Module):
    """
    Decoder with weights tied to an encoder.
    Uses transposed weights from the encoder layers in reverse order.
    Gradients flow back to the encoder's weights during backpropagation.
    """
    
    def __init__(
        self,
        encoder: Encoder,
        activation_function: str = None,
        output_activation_function: str = "none"
    ):
        super(TiedDecoder, self).__init__()
        
        self.encoder = encoder
        
        # Use same activation as encoder if not specified
        if activation_function is None:
            activation_function = encoder.activation_function
        
        self.activation_function = activation_function
        self.output_activation_function = output_activation_function
        
        # Get encoder layers in reverse order for tying
        self.num_layers = len(encoder.linear_layers)
        
        # Create separate biases for decoder (biases cannot be shared due to dimension mismatch)
        # Each decoder layer outputs to the input dimension of the corresponding encoder layer
        self.decoder_biases = nn.ParameterList()
        for layer in reversed(encoder.linear_layers):
            self.decoder_biases.append(nn.Parameter(torch.zeros(layer.in_features)))
        
        # Create activation functions for each decoder layer
        self.activations = nn.ModuleList()
        for i in range(self.num_layers - 1):
            self.activations.append(self._get_activation(activation_function))
        # Output layer activation
        self.activations.append(self._get_activation(output_activation_function))
    
    def _get_activation(self, activation_name: str) -> nn.Module:
        """Returns the activation function module based on the string name."""
        activations = {
            "relu": nn.ReLU(),
            "leaky_relu": nn.LeakyReLU(),
            "elu": nn.ELU(),
            "selu": nn.SELU(),
            "gelu": nn.GELU(),
            "tanh": nn.Tanh(),
            "sigmoid": nn.Sigmoid(),
            "softmax": nn.Softmax(dim=-1),
            "softplus": nn.Softplus(),
            "none": nn.Identity(),
            "identity": nn.Identity()
        }
        
        activation_name = activation_name.lower()
        if activation_name not in activations:
            raise ValueError(
                f"Unknown activation function: {activation_name}. "
                f"Available options: {list(activations.keys())}"
            )
        return activations[activation_name]
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Process through layers in reverse order using transposed weights
        for i in range(self.num_layers):
            # Get encoder layer index (reversed)
            encoder_idx = self.num_layers - 1 - i
            encoder_layer = self.encoder.linear_layers[encoder_idx]
            
            # Apply linear transformation with transposed weight
            # F.linear computes: output = input @ weight.T + bias
            # Since encoder weight shape is (out_features, in_features),
            # weight.T has shape (in_features, out_features)
            # We want decoder to go from out_features -> in_features
            # So we use weight.T as the weight matrix for F.linear
            x = F.linear(x, encoder_layer.weight.t(), self.decoder_biases[i])
            
            # Apply activation
            x = self.activations[i](x)
        
        return x
    
    def __repr__(self):
        return (
            f"TiedDecoder(\n"
            f"  tied_to=Encoder with layers {[l.weight.shape for l in self.encoder.linear_layers]},\n"
            f"  activation_function='{self.activation_function}',\n"
            f"  output_activation_function='{self.output_activation_function}'\n"
            f")"
        )
    


def create_tied_decoder(
    encoder: Encoder,
    activation_function: str = None,
    output_activation_function: str = "none"
) -> TiedDecoder:
    """
    Creates a decoder with weights tied to the given encoder.
    
    Args:
        encoder: An initialized Encoder instance
        activation_function: Activation for hidden layers (defaults to encoder's activation)
        output_activation_function: Activation for output layer (defaults to 'none'/identity)
    
    Returns:
        TiedDecoder instance with weights tied to the encoder
    """
    return TiedDecoder(
        encoder=encoder,
        activation_function=activation_function,
        output_activation_function=output_activation_function
    )


class DataFrameDataset(Dataset):
    """PyTorch Dataset wrapper for pandas DataFrame."""
    
    def __init__(self, dataframe):
        self.data = torch.tensor(dataframe.values, dtype=torch.float32)
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        return self.data[idx]


def create_dataloader(dataframe, batch_size, shuffle=True):
    """
    Creates a PyTorch DataLoader from a pandas DataFrame.
    
    Args:
        dataframe: pandas DataFrame with the data
        batch_size: desired batch size
        shuffle: whether to shuffle data each epoch (default True)
    
    Returns:
        DataLoader that yields batches of tensors
    """
    dataset = DataFrameDataset(dataframe)
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        drop_last=False  # Keep partial last batch
    )
    return dataloader






class BalancedDataset(Dataset):
    """Custom Dataset for balanced sampling of blue/red wins."""
    
    def __init__(self, df, label_col='blueWins'):
        """
        Args:
            df: pandas DataFrame with features and labels
            label_col: name of the label column (default: 'blueWins')
        """
        self.df = df.reset_index(drop=True)
        self.label_col = label_col
        
        # Separate indices by class
        self.blue_wins_indices = self.df[self.df[label_col] == 1].index.tolist()
        self.red_wins_indices = self.df[self.df[label_col] == 0].index.tolist()
        
        print(f"Blue wins samples: {len(self.blue_wins_indices)}")
        print(f"Red wins samples: {len(self.red_wins_indices)}")
        
    def __len__(self):
        return len(self.df)
    
    def __getitem__(self, idx):
        """Get a single sample."""
        row = self.df.iloc[idx]
        
        # Separate features and label
        label = torch.tensor(row[self.label_col], dtype=torch.float32)
        features = row.drop(self.label_col).values.astype(np.float32)
        features = torch.tensor(features, dtype=torch.float32)
        
        return features, label


class BalancedBatchSampler:
    """Custom batch sampler that creates balanced batches."""
    
    def __init__(self, blue_wins_indices, red_wins_indices, batch_size, shuffle=True):
        """
        Args:
            blue_wins_indices: list of indices where blue wins
            red_wins_indices: list of indices where red wins
            batch_size: batch size (must be even)
            shuffle: whether to shuffle indices each epoch
        """
        if batch_size % 2 != 0:
            raise ValueError(f"Batch size must be even, got {batch_size}")
        
        self.blue_wins_indices = blue_wins_indices.copy()
        self.red_wins_indices = red_wins_indices.copy()
        self.batch_size = batch_size
        self.shuffle = shuffle
        
        self.total_samples = len(blue_wins_indices) + len(red_wins_indices)
        
    def __iter__(self):
        # Shuffle both pools independently if requested
        if self.shuffle:
            np.random.shuffle(self.blue_wins_indices)
            np.random.shuffle(self.red_wins_indices)
        
        blue_idx = 0
        red_idx = 0
        half_batch = self.batch_size // 2
        
        # Create balanced batches
        while blue_idx + half_batch <= len(self.blue_wins_indices) and \
              red_idx + half_batch <= len(self.red_wins_indices):
            
            # Get half batch from each pool
            blue_batch = self.blue_wins_indices[blue_idx:blue_idx + half_batch]
            red_batch = self.red_wins_indices[red_idx:red_idx + half_batch]
            
            # Combine and shuffle within batch
            batch = blue_batch + red_batch
            np.random.shuffle(batch)
            
            yield batch
            
            blue_idx += half_batch
            red_idx += half_batch
        
        # Handle remaining samples (final partial batch)
        remaining = []
        if blue_idx < len(self.blue_wins_indices):
            remaining.extend(self.blue_wins_indices[blue_idx:])
        if red_idx < len(self.red_wins_indices):
            remaining.extend(self.red_wins_indices[red_idx:])
        
        if len(remaining) > 0:
            np.random.shuffle(remaining)
            yield remaining
    
    def __len__(self):
        """Return number of batches."""
        half_batch = self.batch_size // 2
        
        # Calculate number of balanced batches
        num_balanced = min(
            len(self.blue_wins_indices) // half_batch,
            len(self.red_wins_indices) // half_batch
        )
        
        # Check if there are remaining samples
        blue_remaining = len(self.blue_wins_indices) - (num_balanced * half_batch)
        red_remaining = len(self.red_wins_indices) - (num_balanced * half_batch)
        has_partial = (blue_remaining + red_remaining) > 0
        
        return num_balanced + (1 if has_partial else 0)


class SimpleDataset(Dataset):
    """Simple dataset for validation (no balancing needed)."""
    
    def __init__(self, df, label_col='blueWins'):
        """
        Args:
            df: pandas DataFrame with features and labels
            label_col: name of the label column (default: 'blueWins')
        """
        self.df = df.reset_index(drop=True)
        self.label_col = label_col
        
    def __len__(self):
        return len(self.df)
    
    def __getitem__(self, idx):
        """Get a single sample."""
        row = self.df.iloc[idx]
        
        # Separate features and label
        label = torch.tensor(row[self.label_col], dtype=torch.float32)
        features = row.drop(self.label_col).values.astype(np.float32)
        features = torch.tensor(features, dtype=torch.float32)
        
        return features, label


def create_train_dataloader(train_df, batch_size, label_col='blueWins', num_workers=0):
    """
    Create a training dataloader with balanced batches.
    
    Args:
        train_df: training DataFrame
        batch_size: batch size (must be even)
        label_col: name of the label column
        num_workers: number of worker processes
    
    Returns:
        DataLoader with balanced sampling
    """
    dataset = BalancedDataset(train_df, label_col=label_col)
    
    batch_sampler = BalancedBatchSampler(
        blue_wins_indices=dataset.blue_wins_indices,
        red_wins_indices=dataset.red_wins_indices,
        batch_size=batch_size,
        shuffle=True  # Different batches each epoch
    )
    
    # Note: when using batch_sampler, we don't specify batch_size, shuffle, or sampler
    dataloader = DataLoader(
        dataset,
        batch_sampler=batch_sampler,
        num_workers=num_workers,
        pin_memory=True if torch.cuda.is_available() else False
    )
    
    return dataloader



def create_val_dataloader(val_df, batch_size, label_col='blueWins', num_workers=0, seed=42):
    """
    Create a validation dataloader with PERMANENTLY fixed batches.
    Every epoch will see the exact same batches in the exact same order.
    """
    dataset = SimpleDataset(val_df, label_col=label_col)
    
    # 1. Create a static list of shuffled indices
    # We use a localized RandomState to ensure this specific shuffle is 
    # isolated from other random calls in your code.
    rs = np.random.RandomState(seed)
    indices = rs.permutation(len(dataset))
    
    # 2. Create a Subset
    # This 'bakes' the shuffled order into the dataset object itself.
    # When we iterate over this subset, index 0 is actually indices[0], etc.
    val_subset = Subset(dataset, indices)
    
    # 3. Create DataLoader with shuffle=False
    # Since the Subset is already permuted, reading it sequentially (shuffle=False)
    # yields the data in that fixed, shuffled order every single time.
    dataloader = DataLoader(
        val_subset,
        batch_size=batch_size,
        shuffle=False,      # CRITICAL: Must be False to keep order fixed
        num_workers=num_workers,
        pin_memory=True if torch.cuda.is_available() else False,
        drop_last=False     # Ensures the final partial batch is included
    )
    
    return dataloader










class ResidualBlock(nn.Module):
    """A single block of hidden layers with optional dropout and batch normalization."""
    
    def __init__(
        self,
        input_dim: int,
        hidden_dims: list,
        activation_function: str,
        dropout_rate: float,
        batch_norm: bool,
        weight_init: str
    ):
        super(ResidualBlock, self).__init__()
        
        self.layers = nn.ModuleList()
        prev_dim = input_dim
        
        for i, hidden_dim in enumerate(hidden_dims):
            # Linear layer
            self.layers.append(nn.Linear(prev_dim, hidden_dim))
            
            # Batch Normalization (after linear, before activation)
            if batch_norm:
                self.layers.append(nn.BatchNorm1d(hidden_dim))
            
            # Activation
            self.layers.append(self._get_activation(activation_function))
            
            # Dropout (except after the last layer in the block)
            if dropout_rate > 0.0 and i < len(hidden_dims) - 1:
                self.layers.append(nn.Dropout(dropout_rate))
            
            prev_dim = hidden_dim
        
        # Initialize weights
        self._initialize_weights(weight_init)
    
    def _get_activation(self, activation_name: str) -> nn.Module:
        """Returns the activation function module based on the string name."""
        activations = {
            "relu": nn.ReLU(),
            "leaky_relu": nn.LeakyReLU(),
            "elu": nn.ELU(),
            "selu": nn.SELU(),
            "gelu": nn.GELU(),
            "tanh": nn.Tanh(),
            "sigmoid": nn.Sigmoid(),
            "softmax": nn.Softmax(dim=-1),
            "softplus": nn.Softplus(),
            "none": nn.Identity(),
            "identity": nn.Identity()
        }
        
        activation_name = activation_name.lower()
        if activation_name not in activations:
            raise ValueError(
                f"Unknown activation function: {activation_name}. "
                f"Available options: {list(activations.keys())}"
            )
        return activations[activation_name]
    
    def _initialize_weights(self, weight_init: str):
        """Applies the specified weight initialization to all linear layers."""
        init_methods = {
            "xavier_uniform": nn.init.xavier_uniform_,
            "xavier_normal": nn.init.xavier_normal_,
            "kaiming_uniform": lambda w: nn.init.kaiming_uniform_(w, nonlinearity='relu'),
            "kaiming_normal": lambda w: nn.init.kaiming_normal_(w, nonlinearity='relu'),
            "orthogonal": nn.init.orthogonal_,
            "uniform": nn.init.uniform_,
            "normal": nn.init.normal_,
            "zeros": nn.init.zeros_,
            "ones": nn.init.ones_
        }
        
        weight_init = weight_init.lower()
        if weight_init not in init_methods:
            raise ValueError(
                f"Unknown weight initialization: {weight_init}. "
                f"Available options: {list(init_methods.keys())}"
            )
        
        init_fn = init_methods[weight_init]
        
        for layer in self.layers:
            if isinstance(layer, nn.Linear):
                init_fn(layer.weight)
                if layer.bias is not None:
                    nn.init.zeros_(layer.bias)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x)
        return x


class ResidualClassifier(nn.Module):
    def __init__(
        self,
        input_dims: int,
        hidden_dims: list,
        repeat_hidden_dims: int = 1,
        final_layer_neurons: int = 1,
        activation_function: str = "relu",
        final_layer_activation_function: str = "sigmoid",
        weight_init: str = "xavier_uniform",
        dropout_rate: float = 0.0,
        batch_norm: bool = False,
        layer_norm: bool = False
    ):
        """
        Residual Neural Network Classifier with repeating blocks.
        
        Args:
            input_dims: Dimensionality of input features
            hidden_dims: List defining the architecture of each block (e.g., [10, 20, 10])
            repeat_hidden_dims: Number of times to repeat the hidden_dims block
            final_layer_neurons: Number of output neurons (default 1 for binary classification)
            activation_function: Activation function for all hidden layers
            final_layer_activation_function: Activation function for final layer
            weight_init: Weight initialization method
            dropout_rate: Dropout rate for hidden layers (0.0 means no dropout)
            batch_norm: Whether to use batch normalization within each block
            layer_norm: Whether to use layer normalization between blocks
        """
        super(ResidualClassifier, self).__init__()
        
        if len(hidden_dims) == 0:
            raise ValueError("hidden_dims must contain at least one dimension")
        
        if repeat_hidden_dims < 1:
            raise ValueError("repeat_hidden_dims must be at least 1")
        
        self.input_dims = input_dims
        self.hidden_dims = hidden_dims
        self.repeat_hidden_dims = repeat_hidden_dims
        self.final_layer_neurons = final_layer_neurons
        self.activation_function = activation_function
        self.final_layer_activation_function = final_layer_activation_function
        self.weight_init = weight_init
        self.dropout_rate = dropout_rate
        self.batch_norm = batch_norm
        self.layer_norm = layer_norm
        
        # First block (no residual connection)
        self.first_block = ResidualBlock(
            input_dim=input_dims,
            hidden_dims=hidden_dims,
            activation_function=activation_function,
            dropout_rate=dropout_rate,
            batch_norm=batch_norm,
            weight_init=weight_init
        )
        
        # Repeated blocks with residual connections
        self.residual_blocks = nn.ModuleList()
        self.layer_norms = nn.ModuleList() if layer_norm else None
        
        residual_input_dim = hidden_dims[-1]  # Output of previous block
        
        for _ in range(repeat_hidden_dims - 1):
            # Check if residual connection is possible
            if residual_input_dim != hidden_dims[-1]:
                raise ValueError(
                    f"For residual connections, input dim must equal output dim. "
                    f"Expected input_dim={residual_input_dim} but hidden_dims[-1]={hidden_dims[-1]}"
                )
            
            block = ResidualBlock(
                input_dim=residual_input_dim,
                hidden_dims=hidden_dims,
                activation_function=activation_function,
                dropout_rate=dropout_rate,
                batch_norm=batch_norm,
                weight_init=weight_init
            )
            self.residual_blocks.append(block)
            
            if layer_norm:
                self.layer_norms.append(nn.LayerNorm(residual_input_dim))
        
        # Final output layer
        final_input_dim = hidden_dims[-1]
        self.final_layer = nn.Linear(final_input_dim, final_layer_neurons)
        self.final_activation = self._get_activation(final_layer_activation_function)
        
        # Initialize final layer weights
        self._initialize_final_layer()
    
    def _get_activation(self, activation_name: str) -> nn.Module:
        """Returns the activation function module based on the string name."""
        activations = {
            "relu": nn.ReLU(),
            "leaky_relu": nn.LeakyReLU(),
            "elu": nn.ELU(),
            "selu": nn.SELU(),
            "gelu": nn.GELU(),
            "tanh": nn.Tanh(),
            "sigmoid": nn.Sigmoid(),
            "softmax": nn.Softmax(dim=-1),
            "softplus": nn.Softplus(),
            "none": nn.Identity(),
            "identity": nn.Identity()
        }
        
        activation_name = activation_name.lower()
        if activation_name not in activations:
            raise ValueError(
                f"Unknown activation function: {activation_name}. "
                f"Available options: {list(activations.keys())}"
            )
        return activations[activation_name]
    
    def _initialize_final_layer(self):
        """Initialize the final layer weights."""
        init_methods = {
            "xavier_uniform": nn.init.xavier_uniform_,
            "xavier_normal": nn.init.xavier_normal_,
            "kaiming_uniform": lambda w: nn.init.kaiming_uniform_(w, nonlinearity='relu'),
            "kaiming_normal": lambda w: nn.init.kaiming_normal_(w, nonlinearity='relu'),
            "orthogonal": nn.init.orthogonal_,
            "uniform": nn.init.uniform_,
            "normal": nn.init.normal_,
            "zeros": nn.init.zeros_,
            "ones": nn.init.ones_
        }
        
        weight_init = self.weight_init.lower()
        init_fn = init_methods[weight_init]
        
        init_fn(self.final_layer.weight)
        if self.final_layer.bias is not None:
            nn.init.zeros_(self.final_layer.bias)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # First block (no residual)
        x = self.first_block(x)
        
        # Residual blocks
        for i, block in enumerate(self.residual_blocks):
            residual = x
            x = block(x)
            x = x + residual  # Residual connection
            
            # Apply layer normalization if enabled
            if self.layer_norm:
                x = self.layer_norms[i](x)
        
        # Final layer
        x = self.final_layer(x)
        x = self.final_activation(x)
        
        return x
    
    def __repr__(self):
        return (
            f"ResidualClassifier(\n"
            f"  input_dims={self.input_dims},\n"
            f"  hidden_dims={self.hidden_dims},\n"
            f"  repeat_hidden_dims={self.repeat_hidden_dims},\n"
            f"  final_layer_neurons={self.final_layer_neurons},\n"
            f"  activation_function='{self.activation_function}',\n"
            f"  final_layer_activation_function='{self.final_layer_activation_function}',\n"
            f"  weight_init='{self.weight_init}',\n"
            f"  dropout_rate={self.dropout_rate},\n"
            f"  batch_norm={self.batch_norm},\n"
            f"  layer_norm={self.layer_norm}\n"
            f")"
        )


def save_prediction_checkpoint(path, model, optimizer, scheduler, epoch, best_val_loss, extra_info=None):
    """Save a checkpoint with all model states and training information."""
    state_dict = {
        'epoch': epoch,
        'model': model.state_dict(),
        'optimizer': optimizer.state_dict(),
        'timestamp': datetime.now().isoformat()
    }

    if extra_info is not None:
        state_dict['extra_info'] = extra_info

    if scheduler is not None:
        state_dict['scheduler'] = scheduler.state_dict()

    if best_val_loss is not None:
        state_dict['best_val_loss'] = best_val_loss

    torch.save(state_dict, path)


def load_prediction_checkpoint(path, model, device, optimizer=None, scheduler=None):
    """Load a checkpoint into models and training state."""
    checkpoint = torch.load(path, map_location=device)

    # Load model
    if 'model' in checkpoint:
        try:
            model.load_state_dict(checkpoint['model'])
            print(f"Successfully loaded model")
        except Exception as e:
            print(f"Failed to load model: {e}")




    # Load optimizer if provided
    if optimizer is not None and 'optimizer' in checkpoint:
        optimizer.load_state_dict(checkpoint['optimizer'])
        print(f"Successfully loaded optimizer, beginning with learning rate {optimizer.param_groups[0]['lr']}")

    # Load scheduler if provided
    if scheduler is not None and 'scheduler' in checkpoint:
        scheduler.load_state_dict(checkpoint['scheduler'])
        print(f"Successfully loaded scheduler")

    return (
        checkpoint.get('epoch', -1),
        checkpoint.get('extra_info', None),
        checkpoint.get('best_val_loss', None)
    )

def weighted_binary_cross_entropy(preds, batch_labels):
    """
    Calculates weighted BCE loss dynamically based on batch statistics.
    
    Args:
        preds: Tensor of shape [batch_size, 1] with values in [0.0, 1.0]
        batch_labels: Tensor of shape [batch_size] with values 0 or 1
    """
    # 1. Reshape labels to match preds: [batch_size] -> [batch_size, 1]
    targets = batch_labels.view(-1, 1).float()
    
    # 2. Calculate class counts in this batch
    num_pos = targets.sum()
    num_neg = targets.shape[0] - num_pos
    
    # 3. Calculate the weight for the positive class
    # Formula: neg / pos. 
    # If positives are rare (minority), this weight will be > 1.
    # We add 1e-6 to avoid division by zero if a batch has no positive samples.
    pos_weight = num_neg / (num_pos + 1e-6)
    
    # 4. Create a weight vector for the batch
    # If sample is 1, weight = pos_weight. If sample is 0, weight = 1.0
    weight_vector = targets * pos_weight + (1 - targets)
    
    # 5. Calculate loss using the functional API
    # Note: 'weight' argument must match the shape of the input
    loss = F.binary_cross_entropy(preds, targets, weight=weight_vector, reduction='mean')
    
    return loss






def train_prediction_model(
    # Dataloaders
    train_loader,
    val_loader,

    # Network
    model, 


    # Optimizer parameters
    optimizer_type='AdamW',
    learning_rate=1e-4,
    weight_decay=1e-6,

    scheduler_type='plateau', 
    scheduler_params=None,

    # Training parameters
    num_epochs=30,
    grad_clip_value=1.0,

    # Early stopping parameters
    early_stopping=True,
    patience=5,
    min_delta=0.001,

    # Checkpointing
    save_dir='./checkpoints',
    save_best_only=True,
    save_freq_epochs=1,
    auto_rescue=True,

    # Logging
    log_freq_batches=10,
    verbose=1,

    # Device
    device='cuda',

    # Used for continuing training from checkpoint
    optimizer=None, 
    scheduler=None,  
    continue_from_epoch=None,
    best_validation_criterio_loss_till_now=None,
):
    """
    Comprehensive training loop for model.
    """
    if device == 'cuda' and not torch.cuda.is_available():
        print("WARNING: CUDA requested but not available. Falling back to CPU.")
        device = 'cpu'

    print(f"Using device: {device}")
    if device == 'cuda':
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    # Move both model and  to device
    model.to(device)


    # Create directory for checkpoints
    os.makedirs(save_dir, exist_ok=True)

    def make_json_serializable(obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, list):
            return [make_json_serializable(item) for item in obj]
        elif isinstance(obj, dict):
            return {key: make_json_serializable(value) for key, value in obj.items()}
        else:
            return obj

    def save_rescue_checkpoint(signal_received=None, frame=None):
        """Save a rescue checkpoint and exit gracefully if needed"""
        nonlocal epoch, batch_idx, best_val_loss
        try:
            rescue_path = os.path.join(save_dir, f"rescue_checkpoint_epoch_{epoch}_batch_{batch_idx}.pt")
            print(f"\n\n{'='*50}")
            if signal_received:
                print(f"Signal {signal_received} received. Saving rescue checkpoint...")
            else:
                print(f"Exception detected. Saving rescue checkpoint...")

            # Save current state (including )
            save_prediction_checkpoint(
                rescue_path, model, optimizer, scheduler, epoch, best_val_loss,
                extra_info={'interrupted_at_batch': batch_idx, 'exception': traceback.format_exc()}
            )
            
            run_hyperparameters = {}
            run_hyperparameters['train_dataloader_batch_size'] = len(train_loader)
            
            

            n_parameters = count_parameters(model)
             
            run_hyperparameters['model_trainable_parameter_count'] = n_parameters

            run_hyperparameters['model_hidden_dims'] = model.hidden_dims
            run_hyperparameters['model_repeat_hidden_dims'] = model.repeat_hidden_dims


            model_activation = model.activation_function
            run_hyperparameters['model_activation'] = model_activation

            model_dropout_rate = model.dropout_rate 
            run_hyperparameters['model_dropout_rate'] = model_dropout_rate

            model_layer_norm = model.layer_norm 
            run_hyperparameters['model_layer_norm'] = model_layer_norm

            model_batch_norm = model.batch_norm 
            run_hyperparameters['model_batch_norm'] = model_batch_norm

            model_weight_init = model.weight_init 
            run_hyperparameters['model_weight_init'] = model_weight_init

            run_hyperparameters['grad_clip_value'] = grad_clip_value

            with open(os.path.join(save_dir, f"run_from_epochs_{start_epoch}_to_{epoch}.json"), "w") as f:
                serializable_run_hyperparameters = make_json_serializable(run_hyperparameters)
                json.dump(serializable_run_hyperparameters, f, indent=2)

            print(f"Rescue checkpoint saved to: {rescue_path}")
            print(f"You can resume training from this checkpoint later.")
            print(f"{'='*50}\n")

            if signal_received:
                sys.exit(0)

        except Exception as e:
            print(f"Failed to save rescue checkpoint: {e}")

    epoch = 0 if continue_from_epoch is None else continue_from_epoch
    batch_idx = 0

    if auto_rescue:
        signal.signal(signal.SIGINT, save_rescue_checkpoint)
        signal.signal(signal.SIGTERM, save_rescue_checkpoint)

    train_batches = len(train_loader)
    val_batches = len(val_loader)

    # Create parameter lists - include BOTH model params AND  biases
    all_params = []

    # model parameters
    for name, param in model.named_parameters():
        all_params.append(param)


    if optimizer is None:
        if optimizer_type == 'Adam':
            print(f"Initializing new Adam optimizer with learning rate: {learning_rate}")
            optimizer = Adam(all_params, lr=learning_rate)
        elif optimizer_type == 'AdamW':
            print(f"Initializing new AdamW optimizer with learning rate: {learning_rate}, and weight decay {weight_decay}")
            optimizer = AdamW(all_params, lr=learning_rate, weight_decay=weight_decay)
        else:
            raise ValueError(f"Unsupported optimizer_type: {optimizer_type}")

    if scheduler is None:
        print(f"Initializing new scheduler: {scheduler_type} with params: {scheduler_params}")
        if scheduler_type == 'plateau':
            scheduler_params = scheduler_params or {'mode': 'min', 'factor': 0.1, 'patience': 5, 'verbose': verbose > 0}
            scheduler = ReduceLROnPlateau(optimizer, **scheduler_params)
        else:
            raise ValueError(f"Unsupported scheduler_type: {scheduler_type}")

    if (optimizer is not None) and (learning_rate != optimizer.param_groups[0]['lr']):
        optimizer.param_groups[0]['lr'] = learning_rate
        print(f"Manually resetting loaded optimizer's learning rate to {optimizer.param_groups[0]['lr']}")

    if (optimizer is not None) and (weight_decay != optimizer.param_groups[0].get('weight_decay', 0)):
        optimizer.param_groups[0]['weight_decay'] = weight_decay
        print(f"Manually resetting loaded optimizer's weight decay to {optimizer.param_groups[0]['weight_decay']}")

    # Initialize early stopping variables
    best_val_loss = 0.0
    if best_validation_criterio_loss_till_now is not None:
        best_val_loss = best_validation_criterio_loss_till_now
    patience_counter = 0

    # Define forward pass function
    def forward_pass(
        model,
        batch,
    ):
        """Forward pass."""

        batch_tensor, batch_labels = batch[0], batch[1]
        batch_tensor = batch_tensor.to(device)
        batch_labels = batch_labels.to(device)
        preds = model(batch_tensor)
        total_loss = weighted_binary_cross_entropy(preds, batch_labels)

        return total_loss, total_loss.item(), [x[0] for x in preds.tolist()], batch_labels
    










    # Training loop
    start_epoch = 0
    if continue_from_epoch is not None:
        start_epoch = continue_from_epoch

    try:
        for epoch in range(start_epoch, start_epoch + num_epochs):
            all_train_preds = []
            all_train_labels = []

            epoch_metrics = {}
            epoch_start_time = time.time()

            # Set models to training mode
            model.train()

            # Initialize metrics
            train_total_loss_ = 0.0


            mean_grad_norm_ = 0.0
            percentage_of_batches_clipped_in_epoch = 0.0
            batch_count = 0

            if verbose > 0:
                print(f"\n{'='*20} Epoch {epoch}/{start_epoch + num_epochs - 1} {'='*20}")

            # Training loop
            for batch_idx, batch in enumerate(train_loader):
                # Move batch to device
                

                optimizer.zero_grad()

                total_loss_, total_loss_np, batch_preds, batch_labels = forward_pass(
                    model=model,
                    batch=batch,
                )

                if torch.isnan(total_loss_) or torch.isinf(total_loss_):
                    print(f"Invalid total_loss_ value: {total_loss_.item()}, skipping batch")
                    continue
                all_train_preds.append(batch_preds)
                all_train_labels.append(batch_labels)
                total_loss_.backward()

                # Check gradients for model
                for name, param in model.named_parameters():
                    if param.grad is not None:
                        if torch.isnan(param.grad).any():
                            print(f"NaN gradients detected in model {name}")
                            param.grad[torch.isnan(param.grad)] = 0.0
                        if torch.isinf(param.grad).any():
                            print(f"Inf gradients detected in model {name}")
                            param.grad[torch.isinf(param.grad)] = 0.0
                        if verbose > 1:
                            grad_norm_print = param.grad.norm().item()
                            if grad_norm_print > 10.0:
                                print(f"High gradient norm in model {name}: {grad_norm_print}")
                            if grad_norm_print < 0.00001:
                                print(f"Low gradient norm in model {name}: {grad_norm_print}")


                # Gradient clipping
                if grad_clip_value is not None:
                    grad_norm = torch.nn.utils.clip_grad_norm_(all_params, grad_clip_value)
                    if grad_norm > grad_clip_value:
                        percentage_of_batches_clipped_in_epoch += 1.0
                        if verbose > 1:
                            print(f"Grad clipping activated, grad_norm before clipping: {grad_norm}")

                optimizer.step()

                if grad_clip_value is not None:
                    mean_grad_norm_ += grad_norm.item()

                train_total_loss_ += total_loss_np

                batch_count += 1

                if verbose > 0 and batch_idx % log_freq_batches == 0:
                    log_msg = f"Batch {batch_idx}/{train_batches} - Total Loss: {total_loss_np:.4f}"
                    print(log_msg)
                    if grad_clip_value is not None:
                        print(f"Grad norm of batch: {grad_norm.item():.4f}\n")


            all_train_preds = [train for sublist in all_train_preds for train in sublist]
            all_train_labels = [train for sublist in all_train_labels for train in sublist]
            all_train_labels = [x.cpu() for x in all_train_labels]


            all_train_preds_np = np.array(all_train_preds)
            all_train_labels_np = np.array(all_train_labels)

            fpr, tpr, _ = roc_curve(all_train_labels_np, all_train_preds_np)
            train_roc_auc = auc(fpr, tpr)
            
            # Calculate epoch metrics
            mean_grad_norm_ /= max(1, batch_count)
            train_total_loss_ /= max(1, batch_count)
            percentage_of_batches_clipped_in_epoch /= max(1, batch_count)

            # Validation phase
            val_total_loss_ = 0.0
            val_batch_count = 0

            # Set models to evaluation mode
            model.eval()


            epoch_saving_path = os.path.join(save_dir, f"epoch_{epoch}")
            os.makedirs(epoch_saving_path, exist_ok=True)

            print("Beginning validation phase")
            all_val_preds = []
            all_val_labels = []
            with torch.no_grad():
                for batch_idx, batch in enumerate(val_loader):
                    # Move batch to device
                    

                    total_loss_, total_loss_np, batch_preds, batch_labels = forward_pass(
                        model=model,
                        batch=batch,
                    )

                    if total_loss_ is not None:
                        all_val_preds.append(batch_preds)
                        all_val_labels.append(batch_labels)
                        val_total_loss_ += total_loss_np
                        if verbose > 0 and batch_idx % log_freq_batches == 0:
                            log_msg = f"Val Batch {batch_idx}/{val_batches} - Total Loss: {total_loss_np:.4f}"
                            print(log_msg)

                    val_batch_count += 1

            # Calculate validation metrics
            val_total_loss_ /= max(1, val_batch_count)

            all_val_preds = [val for sublist in all_val_preds for val in sublist]
            all_val_labels = [val for sublist in all_val_labels for val in sublist]
            all_val_labels = [x.cpu() for x in all_val_labels]


            all_val_preds_np = np.array(all_val_preds)
            all_val_labels_np = np.array(all_val_labels)

            fpr, tpr, _ = roc_curve(all_val_labels_np, all_val_preds_np)
            val_roc_auc = auc(fpr, tpr)

            # Update epoch_metrics
            epoch_metrics['epoch'] = epoch
            epoch_metrics['percentage_of_batches_clipped_in_epoch'] = percentage_of_batches_clipped_in_epoch * 100
            epoch_metrics['mean_grad_norm_'] = mean_grad_norm_

            epoch_metrics['train_total_loss_'] = train_total_loss_
            epoch_metrics['train_roc_auc'] = train_roc_auc


            epoch_metrics['val_total_loss_'] = val_total_loss_
            epoch_metrics['val_roc_auc'] = val_roc_auc


            current_lr = optimizer.param_groups[0]['lr']
            epoch_metrics['learning_rates'] = current_lr

            validation_criterio = val_roc_auc
            epoch_metrics['validation_criterio'] = validation_criterio

            if validation_criterio > best_val_loss + min_delta:
                best_val_loss = validation_criterio
                epoch_metrics['best_validation_criterio_loss_till_now'] = validation_criterio
                print(f"Found best validation criterio loss till now: {validation_criterio:.4f}, on epoch {epoch}")

                best_model_path = os.path.join(save_dir, "best_model.pt")
                save_prediction_checkpoint(best_model_path, model,optimizer, scheduler, epoch, best_val_loss)
                if verbose > 0:
                    print(f"New best model saved with val_loss: {best_val_loss:.4f}")

                patience_counter = 0
            else:
                epoch_metrics['best_validation_criterio_loss_till_now'] = best_val_loss
                if early_stopping:
                    patience_counter += 1
                    if verbose > 0:
                        print(f"Early stopping patience: {patience_counter}/{patience}")

            with open(os.path.join(epoch_saving_path, "epoch_metrics.json"), "w") as f:
                serializable_epoch_metrics = make_json_serializable(epoch_metrics)
                json.dump(serializable_epoch_metrics, f, indent=2)

            if scheduler is not None:
                if scheduler_type == 'plateau':
                    scheduler.step(validation_criterio)
                else:
                    scheduler.step()

            epoch_time = time.time() - epoch_start_time

            if verbose > 0:
                print(f"\nEpoch {epoch}/{start_epoch + num_epochs - 1} completed in {epoch_time:.2f}s")
                print(f"Percentage of batches clipped: {percentage_of_batches_clipped_in_epoch * 100:.1f}%")
                if grad_clip_value is not None:
                    print(f"Mean grad norm: {mean_grad_norm_:.4f}")

                print(f"Mean train loss: {train_total_loss_:.4f}")
                print(f"Train roc auc score: {train_roc_auc:.4f}")


                print(f"Mean val loss: {val_total_loss_:.4f}")
                print(f"Val roc auc score: {val_roc_auc:.4f}")

                print(f"Learning Rate: {current_lr:.6f}")

            if (epoch) % save_freq_epochs == 0:
                if not save_best_only:
                    checkpoint_path = os.path.join(save_dir, f"checkpoint_epoch_{epoch}.pt")
                    save_prediction_checkpoint(checkpoint_path, model, optimizer, scheduler, epoch, best_val_loss)
                    if verbose > 0:
                        print(f"Checkpoint saved to {checkpoint_path}")

            if early_stopping and patience_counter >= patience:
                if verbose > 0:
                    print(f"Early stopping triggered in epoch: {epoch}")
                break

        # Save run hyperparameters
        run_hyperparameters = {}
        run_hyperparameters = {}
        run_hyperparameters['train_dataloader_batch_size'] = len(train_loader)
        
        

        n_parameters = count_parameters(model)
            
        run_hyperparameters['model_trainable_parameter_count'] = n_parameters

        run_hyperparameters['model_hidden_dims'] = model.hidden_dims
        run_hyperparameters['model_repeat_hidden_dims'] = model.repeat_hidden_dims


        model_activation = model.activation_function
        run_hyperparameters['model_activation'] = model_activation

        model_dropout_rate = model.dropout_rate 
        run_hyperparameters['model_dropout_rate'] = model_dropout_rate

        model_layer_norm = model.layer_norm 
        run_hyperparameters['model_layer_norm'] = model_layer_norm

        model_batch_norm = model.batch_norm 
        run_hyperparameters['model_batch_norm'] = model_batch_norm

        model_weight_init = model.weight_init 
        run_hyperparameters['model_weight_init'] = model_weight_init

        run_hyperparameters['grad_clip_value'] = grad_clip_value

        with open(os.path.join(save_dir, f"run_from_epochs_{start_epoch}_to_{epoch + 1}.json"), "w") as f:
            serializable_run_hyperparameters = make_json_serializable(run_hyperparameters)
            json.dump(serializable_run_hyperparameters, f, indent=2)

    except Exception as e:
        if auto_rescue:
            print(f"\nTraining interrupted by exception: {e}")
            save_rescue_checkpoint()
        raise

    finally:
        try:
            if 'epoch' in locals():
                final_path = os.path.join(save_dir, f"checkpoint_epoch_{epoch}.pt")
                save_prediction_checkpoint(final_path, model, optimizer, scheduler, epoch, best_val_loss)
                if verbose > 0:
                    print(f"\nFinal state saved to {final_path}")
            else:
                print("Exception before epoch loop began")
        except Exception as e:
            print(f"Failed to save final checkpoint: {e}")

    if verbose > 0:
        print("\nTraining completed!")
        print(f"Best validation loss: {best_val_loss:.4f}")

    return



def resume_training_from_checkpoint_prediction(
    # Checkpoint to resume from
    checkpoint_path,

    # Dataloaders
    train_loader,
    val_loader,

    # Network
    model, 





    # Resume mode selection
    load_scheduler_and_optimizer=False,

    # Optimizer parameters
    learning_rate=None,
    weight_decay=None,
    optimizer_type='AdamW',

    # Scheduler parameters  
    scheduler_type='plateau',
    scheduler_params=None,
    reset_scheduler_patience=False,

    # Training parameters
    num_epochs=30,
    grad_clip_value=3.0,

    # Early stopping parameters
    early_stopping=False,
    patience=20,
    min_delta=0.001,

    # Checkpointing
    save_dir='./checkpoints',
    save_best_only=False,
    save_freq_epochs=2,
    auto_rescue=True,

    # Logging
    log_freq_batches=50,
    verbose=2,

    # Device
    device='cuda'
):
    """Resume training from a checkpoint."""
    
    if load_scheduler_and_optimizer:
        # Create parameter list for optimizer
        all_params = []
        for name, param in model.named_parameters():
            all_params.append(param)


        if optimizer_type == 'Adam':
            temp_optimizer = Adam(all_params)
        elif optimizer_type == 'AdamW':
            temp_optimizer = AdamW(all_params, weight_decay=weight_decay if weight_decay else 0)

        temp_scheduler = ReduceLROnPlateau(temp_optimizer, mode='min', factor=0.1, patience=5, verbose=True)

        # Load checkpoint
        epoch, extra_info, best_val_loss = load_prediction_checkpoint(
            checkpoint_path, model, device, temp_optimizer, temp_scheduler
        )

        # Override scheduler params if specified
        if scheduler_params is not None:
            print(f"Overriding scheduler params: {scheduler_params}")
            for key, value in scheduler_params.items():
                if hasattr(temp_scheduler, key):
                    setattr(temp_scheduler, key, value)
                    print(f"  {key}: {getattr(temp_scheduler, key)} -> {value}")
                else:
                    print(f"  Warning: scheduler has no attribute '{key}'")
        else:
            if hasattr(temp_scheduler, 'patience'):
                print("Using loaded scheduler")
                print(f"  factor: {temp_scheduler.factor}")
                print(f"  mode: {temp_scheduler.mode}")
                print(f"  threshold: {temp_scheduler.threshold}")
                print(f"  cooldown: {temp_scheduler.cooldown}")
                print(f"  best: {temp_scheduler.best}")

        if reset_scheduler_patience:
            temp_scheduler.num_bad_epochs = 0
            temp_scheduler.cooldown_counter = 0
            print(f"Reset scheduler patience counter. Will wait full {temp_scheduler.patience} epochs before reducing LR.")
        else:
            if temp_scheduler.cooldown_counter > 0:
                print(f"Scheduler in cooldown mode: {temp_scheduler.cooldown_counter} epochs remaining")
            elif temp_scheduler.num_bad_epochs >= temp_scheduler.patience:
                print(f"Scheduler ready to reduce LR on next bad epoch")
            else:
                remaining_epochs = temp_scheduler.patience - temp_scheduler.num_bad_epochs
                print(f"Scheduler: {temp_scheduler.num_bad_epochs}/{temp_scheduler.patience} bad epochs. Will reduce LR after {remaining_epochs} more bad epochs.")

    else:
        epoch, extra_info, best_val_loss = load_prediction_checkpoint(
            checkpoint_path, model, device, None, None
        )

    if extra_info and 'interrupted_at_batch' in extra_info:
        continue_from_epoch = epoch
        print(f"Resuming incomplete epoch {epoch}")
        if 'exception' in extra_info:
            print(f"Previous training was interrupted by exception:\n{extra_info['exception']}")
    else:
        continue_from_epoch = epoch + 1
        print(f"Epoch {epoch} was completed, starting from epoch {epoch + 1}")

    if learning_rate is None:
        if load_scheduler_and_optimizer:
            learning_rate = temp_optimizer.param_groups[0]['lr']
            print(f"Using learning rate from checkpoint: {learning_rate}")
        else:
            print("When load_scheduler_and_optimizer=False you should set Learning Rate")
            sys.exit(1)

    if weight_decay is None:
        if load_scheduler_and_optimizer:
            weight_decay = temp_optimizer.param_groups[0].get('weight_decay', 0)
            print(f"Using weight decay from checkpoint: {weight_decay}")
        else:
            print("When load_scheduler_and_optimizer=False you should set Weight Decay")
            sys.exit(1)

    print(f"Training for {num_epochs} additional epochs (epochs {continue_from_epoch} to {continue_from_epoch + num_epochs - 1})")

    if load_scheduler_and_optimizer:
        return train_prediction_model(
            train_loader=train_loader,
            val_loader=val_loader,
            model=model, 

            learning_rate=learning_rate,
            weight_decay=weight_decay,
            optimizer=temp_optimizer,
            optimizer_type=optimizer_type,
            scheduler=temp_scheduler,
            scheduler_type=scheduler_type,
            scheduler_params=scheduler_params,
            num_epochs=num_epochs,
            grad_clip_value=grad_clip_value,
            continue_from_epoch=continue_from_epoch,
            best_validation_criterio_loss_till_now=best_val_loss,
            early_stopping=early_stopping,
            patience=patience,
            min_delta=min_delta,
            save_dir=save_dir,
            save_best_only=save_best_only,
            save_freq_epochs=save_freq_epochs,
            auto_rescue=auto_rescue,
            log_freq_batches=log_freq_batches,
            verbose=verbose,
            device=device,
        )
    else:
        return train_prediction_model(
            train_loader=train_loader,
            val_loader=val_loader,
            model=model, 

            learning_rate=learning_rate,
            weight_decay=weight_decay,
            optimizer=None,
            optimizer_type=optimizer_type,
            scheduler=None,
            scheduler_type=scheduler_type,
            scheduler_params=scheduler_params,
            num_epochs=num_epochs,
            grad_clip_value=grad_clip_value,
            continue_from_epoch=continue_from_epoch,
            best_validation_criterio_loss_till_now=best_val_loss,
            early_stopping=early_stopping,
            patience=patience,
            min_delta=min_delta,
            save_dir=save_dir,
            save_best_only=save_best_only,
            save_freq_epochs=save_freq_epochs,
            auto_rescue=auto_rescue,
            log_freq_batches=log_freq_batches,
            verbose=verbose,
            device=device,
        )
