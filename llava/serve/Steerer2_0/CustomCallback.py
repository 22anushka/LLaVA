from collections import defaultdict
import csv
from transformers import TrainerCallback

import llava.serve.Steerer2_0.config as config
import torch

import torch.distributed as dist
import datetime
import os

class CustomCallback(TrainerCallback):
    """
    Class to define the callback functions invoked to collect necessary data for steering.
    """

    def __init__(self):
        super().__init__()
        config.step_number = 0
        self.snapshot_steps=[1, 5, 20, 100, 150, 200, 250, 275]
        self.snapshot_dir="./memory_snapshots"
        os.makedirs(self.snapshot_dir, exist_ok=True)
        self.is_recording = False

    def on_train_begin(self, args, state, control, **kwargs):
        # logging and setup for memory snapshots
        pass

    def on_prediction_step(self, args, state, control, **kwargs):
        """
        Event called after a prediction step. (Generation)
        """

        # Synchronize all processes before resetting
        # for all ranks
        if dist.is_initialized():
            dist.barrier()

        model = kwargs["model"]

        # reset cache
        config.unsteered_layer_activations = [[] for _ in range(config.num_layers)]
        config.entailment_layer_activations = [[] for _ in range(config.num_layers)]
        config.contradictory_layer_activations = [[] for _ in range(config.num_layers)]
        config.token_index = None 

        print("Cleared activation cache")
        torch.cuda.empty_cache()

        if model is not None:
            # Handle distributed training (e.g., DataParallel)
            actual_model = model.module if hasattr(model, "module") else model

            # reset loss values
            with torch.no_grad():
                actual_model.ce_loss.zero_()
                actual_model.penalty_loss.zero_()
                actual_model.steering_penalty.zero_()
            
            actual_model.steerer.positive_attn = None  
            actual_model.steerer.negative_attn = None 

            # Reset storage for next step
            if hasattr(actual_model, "layer_distances"):
                actual_model.layer_distances.clear()
            if hasattr(actual_model, "steering_gate_values"):
                actual_model.steering_gate_values.clear()

        return control


    def on_step_end(self, args, state, control, **kwargs):
        """
        Resets attributes and config variables
        """     
        
        
        model = kwargs["model"]

        # Synchronize all processes before resetting
        if dist.is_initialized():
            dist.barrier()

        # wandb logging
        control = self.before_step_end(args, state, control, **kwargs)

        # reset cache
        for layer_num in range(len(config.unsteered_layer_activations)):
            config.unsteered_layer_activations[layer_num] = []
            config.entailment_layer_activations[layer_num] = []
            config.contradictory_layer_activations[layer_num] = []
        
        config.token_index = None 
        config.mask_tokens = None
        
        if model is not None:
            # Handle distributed training (e.g., DataParallel)
            actual_model = model.module if hasattr(model, "module") else model

            # reset loss values
            with torch.no_grad():
                actual_model.ce_loss.zero_()
                actual_model.penalty_loss.zero_()
                actual_model.steering_penalty.zero_()
                actual_model.current_gate_contribution.zero_()   

            actual_model.steerer.positive_attn = None  
            actual_model.steerer.negative_attn = None  
            
            # Reset storage for next step
            if hasattr(actual_model, "layer_distances"):
                actual_model.layer_distances.clear()
            if hasattr(actual_model, "steering_gate_values"):
                actual_model.steering_gate_values.clear()
                 
        # # Force a CUDA synchronization and garbage collection
        torch.cuda.synchronize()
        import gc
        gc.collect()
        torch.cuda.empty_cache()

        return control
    
    # create custom callback_handler for wandb logging right before on_step_ends
    def before_step_end(self, args, state, control, **kwargs):
        """
        Event called right before step_end to log wandb
        """
        
        import wandb
        model = kwargs["model"]

        if model is not None:
            # Handle distributed training (e.g., DataParallel)
            actual_model = model.module if hasattr(model, "module") else model
            logs = {}

            # Synchronize and aggregate losses across all processes
            # dist.all_reduce(actual_model.layer_distances, op=dist.ReduceOp.SUM)
            # dist.all_reduce(actual_model.steering_gate_values, op=dist.ReduceOp.SUM)

            # double check the losses to log and clean
            # Ensure tensor is on the correct device (GPU)
            ce_loss_tensor = actual_model.ce_loss.to(model.device)
            # Synchronize across all processes
            dist.all_reduce(ce_loss_tensor, op=dist.ReduceOp.SUM)

            # Average across processes (optional)
            ce_loss_tensor /= dist.get_world_size()

            if state.is_world_process_zero:
                # Log L2 distances
                if hasattr(actual_model, "layer_distances"):
                    for layer_id, distances in actual_model.layer_distances.items():
                        if distances:
                            avg_distance = sum(distances) / len(distances)
                            logs[f"layer_{layer_id}/l2_distance"] = avg_distance

                # Log steering gate (sigmoid) values
                if hasattr(actual_model, "steering_gate_values"):
                    for layer_id, gate_values in actual_model.steering_gate_values.items():
                        if gate_values:
                            avg_gate = sum(gate_values) / len(gate_values)
                            logs[f"layer_{layer_id}/sigmoid"] = avg_gate

                # Log CE loss
                if hasattr(actual_model, "ce_loss"):
                    logs["ce_loss"] = ce_loss_tensor.item() / config.grad_acc
                    # Log to Trainer's console output
                    print(f"Step {state.global_step}:  CE Loss: {logs['ce_loss']}")

                # Send to WandB
                if logs:
                    wandb.log(logs)

                # Optional: Log a bar chart comparing layers at specific intervals
                if state.global_step % 50 == 0:  # Every 50 steps
                    layer_ids = list(actual_model.steering_gate_values.keys())
                    avg_gates = [
                        sum(actual_model.steering_gate_values[layer]) / len(actual_model.steering_gate_values[layer])
                        for layer in layer_ids
                    ]
                    wandb.log({
                        "sigmoid_by_layer": wandb.plot.bar(
                            wandb.Table(data=[[lid, ag] for lid, ag in zip(layer_ids, avg_gates)], 
                                        columns=["Layer", "Avg Sigmoid"]),
                            "Layer", "Avg Sigmoid",
                            title="Average Sigmoid Values by Layer"
                        )
                    })


                    layer_ids = list(actual_model.layer_distances.keys())
                    avg_gates = [
                        sum(actual_model.layer_distances[layer]) / len(actual_model.layer_distances[layer])
                        for layer in layer_ids
                    ]
                    wandb.log({
                        "l2_dist_by_layer": wandb.plot.bar(
                            wandb.Table(data=[[lid, ag] for lid, ag in zip(layer_ids, avg_gates)], 
                                        columns=["Layer", "Avg L2 dist"]),
                            "Layer", "Avg L2 dist",
                            title="Average L2 distance between unsteered and steered vector by Layer"
                        )
                    })
                    
        # update step count
        config.step_number += 1

        return control

        
    def on_train_end(self, args, state, control, **kwargs):
        # Capture final snapshot for memory profiling
        pass
    
    def on_exception(self, args, state, control, **kwargs):
        # Ensure we save a snapshot and stop recording if an exception occurs
        if self.is_recording:
            timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            snapshot_file = os.path.join(self.snapshot_dir, f"memory_snapshot_exception_{timestamp}.pickle")
            torch.cuda.memory._dump_snapshot(snapshot_file)
            print(f"Exception occurred. Memory snapshot saved to {snapshot_file}")
            
            # Stop recording memory history
            torch.cuda.memory._record_memory_history(enabled=None)
            self.is_recording = False
            print("Memory history recording stopped due to exception")