from transformers import T5Tokenizer, TrainingArguments, Trainer
from torchvision import transforms
import json
import os
import time
from torch.utils.data import DataLoader
import torch
import argparse
from modules.multi_frame_dataset import MultiFrameDataset
from modules.multi_frame_model import print_trainable_parameters, DriveVLMT5
import matplotlib.pyplot as plt
import torch.nn.functional as F
import pandas as pd
from copy import deepcopy
from tqdm import tqdm

from data_processing import build_multitask_data

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

import logging

os.makedirs("logs", exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[
        logging.FileHandler("logs/training_log.txt"),
        logging.StreamHandler()
    ]
)


import builtins as __builtin__

def print(*args, **kwargs):
    # 将输出写入标准输出
    __builtin__.print(*args, **kwargs)
    # 同时写入日志文件
    logging.info(' '.join(map(str, args)))



def save_model(model, model_name):
    # Save the model into the designated folder
    path = os.path.join('multi_frame_results', timestr, model_name + '.pth')
    torch.save(model, path)
    # 保存模型

def save_task_model(model,model_name):
    path = os.path.join('multi_frame_results', timestr, model_name + '.pth')
    torch.save(model, path)

def val_model(dloader, val_model):
    val_model.eval()
    val_loss = 0

    for idx, (inputs, imgs, labels) in tqdm(enumerate(dloader), total=len(dloader)):
        outputs = val_model(inputs, imgs, labels)
        val_loss += outputs.loss.item()

    return val_loss / len(dloader)


def save_stats(train_loss, val_loss, epochs, lr):
    stats_dict = {
        'losses': losses,
        'val losses': val_losses,
        'min train loss': train_loss,
        'min val loss': val_loss,
        'epochs': epochs,
        'learning rate': lr,
        'LM': 'T5-Base',
        'Image Embedding': 'Patch'
    }

    # Save stats into checkpoint
    with open(os.path.join('multi_frame_results', timestr, 'stats.json'), 'w') as f:
        json.dump(stats_dict, f)


def plot_loss(training_loss, val_loss):
    num_epochs = len(training_loss)

    plt.plot(range(1, num_epochs + 1), training_loss, label='Training Loss')
    plt.plot(range(1, num_epochs + 1), val_loss, label='Validation Loss')
    plt.title('Training and Validation Loss')
    plt.xlabel('Num epochs')
    plt.ylabel('Loss')
    plt.legend()
    plt.savefig(os.path.join('multi_frame_results', timestr, 'loss.png'))


def custom_train(train_dataloader,memory_dataloader,train_loss, val_loss, best_model, epochs, learning_rate,tasknumber):
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=0.9, last_epoch=-1, verbose=False)
    t_number = tasknumber
    mse_loss = torch.nn.MSELoss() 
    
    model.add_projection_layer(tasknumber, input_dim=model.model.config.d_model)

    for name, param in model.named_parameters():
        if "projection_layers" in name and str(tasknumber) not in name:
            param.requires_grad = False
            
    for epoch in range(epochs, config.epochs):
        print('-------------------- EPOCH ' + str(epoch) + ' ---------------------')
        model.train()
        epoch_loss = 0
        lambda_mse = min(1.0, epoch / config.epochs) * 0.1 


        for step, (inputs, imgs, labels) in tqdm(enumerate(train_dataloader), total=len(train_dataloader)):

            outputs = model(inputs, imgs, labels)
            task_loss = outputs.loss

            
            projection_loss = 0
            current_projection = model.projection_layers[str(tasknumber)](outputs.hidden_states)
            for i in range(1, tasknumber):
                old_projection = model.projection_layers[str(i)](outputs.hidden_states).detach()
                projection_loss += mse_loss(current_projection, old_projection)

            combined_loss = task_loss + lambda_mse * projection_loss
            

            
            epoch_loss += combined_loss.item()

            if step % config.checkpoint_frequency == 0:
                print()
                print(f'Loss at step {step}: {combined_loss.item()}')


            combined_loss.backward()
            optimizer.step()
            optimizer.zero_grad()
            
        if memory_dataloader is not None and epoch < 3:
            for step, (inputs, imgs, labels) in tqdm(enumerate(memory_dataloader), total=len(memory_dataloader)):


                with torch.no_grad():
                    teacher_outputs = teacher_model(inputs, imgs, labels)
                outputs = model(inputs, imgs,labels)
                
                teacher_probs = F.softmax(teacher_outputs.logits, dim=-1)
                student_log_probs = F.log_softmax(outputs.logits, dim=-1)


                distillation_loss = F.kl_div(student_log_probs, teacher_probs, reduction='batchmean')

                true_loss = outputs.loss

                alpha = 0.7
                temperature = 2  


                distillation_loss = (distillation_loss * (temperature ** 2))

                combined_loss = alpha * distillation_loss + (1 - alpha) * true_loss
                
                epoch_loss += combined_loss.item()

                if step % config.checkpoint_frequency == 0:
                    print()
                    print(f'Loss at step {step}: {combined_loss.item()}')


                combined_loss.backward()
                optimizer.step()
                optimizer.zero_grad()


        if tasknumber == 1 or epoch == 3:
            epoch_train_loss = epoch_loss / (len(train_dataloader))
        else:
            epoch_train_loss = epoch_loss / (len(train_dataloader)+len(memory_dataloader))
        losses.append(epoch_train_loss)

        epoch_val_loss = val_model(val_dataloader, model)
        val_losses.append(epoch_val_loss)

        if not val_loss or min(epoch_val_loss, val_loss) == epoch_val_loss:
            val_loss = epoch_val_loss
            best_model = deepcopy(model.state_dict())
        if not train_loss or min(train_loss, epoch_train_loss) == epoch_train_loss:
            train_loss = epoch_train_loss

        # Adjust learning rate scheduler
        scheduler.step()
        print('tasknumber: '+ str(tasknumber))
        print('epoch:'+ str(epoch))
        print('Training Loss: ' + str(epoch_train_loss))
        print('Validation Loss: ' + str(epoch_val_loss))
        print('---------------------------------------------')

        # Save model and stats for checkpoints
        save_model(best_model, 'latest_model')
        epochs += 1
        save_stats(train_loss, val_loss, epochs, scheduler.get_last_lr()[0])
    
    save_task_model(best_model,f'task_{t_number}')
    
    return train_loss, val_loss


def train():
    training_config = TrainingArguments(
        output_dir="agopalkr/EfficientDriveLM",
        learning_rate=config.learning_rate,
        per_device_train_batch_size=config.batch_size,
        per_device_eval_batch_size=config.batch_size,
        num_train_epochs=config.epochs,
        weight_decay=config.weight_decay,
        evaluation_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
    )

    trainer = Trainer(
        model=model,
        config=training_config,
        train_dataset=train_dset,
        eval_dataset=val_dset,
    )

    trainer.train()



def save_experiment(statistics):
    """
    Saves the experiment multi_frame_results to a csv
    :param config: The hyperparameters used
    :param statistics: The accuracies for the training, validation, and test sets
    """
    trial_dict = {
        'Model name': [timestr],
        'Learning rate': [config.learning_rate],
        'Weight decay': [config.weight_decay],
        'Batch size': [config.batch_size],
        'Epochs': [config.epochs],
        'LoRA finetuning': [config.lora],
        'GPA Hidden Size': [config.gpa_hidden_size],
        'LoRA Dimension': [config.lora_dim],
        'LoRA Alpha': [config.lora_alpha],
        'LoRA Dropout': [config.lora_dropout],
        'Freeze T5': [config.freeze_lm],
        'Min Training Loss': [statistics[0]],
        'Min Validation Loss': [statistics[1]],
        'Min Testing Loss': [statistics[2]],
        'Task number': [statistics[3]]
    }

    
    new_data = pd.DataFrame(trial_dict)
    results_file = os.path.join('multi_frame_results', timestr, 'multi_frame_results.csv')
    
    os.makedirs(os.path.dirname(results_file), exist_ok=True)
    
    if os.path.exists(results_file):
        existing_data = pd.read_csv(results_file)
        combined_data = pd.concat([existing_data, new_data])
    else:
        combined_data = new_data

    combined_data.to_csv(results_file, index=False, header=True)

def params():

    parser = argparse.ArgumentParser()
    parser.add_argument("--learning-rate", default=1e-4, type=float,
                        help="Model learning rate starting point, default is 1e-4.")
    parser.add_argument("--batch-size", default=4, type=int,
                        help="Batch size per GPU/CPU for training and evaluation, defaults to 4.")
    parser.add_argument("--weight-decay", default=0.05, type=float,
                        help="L2 Regularization, default is 0.05")
    parser.add_argument("--epochs", default=15, type=int,
                        help="Number of epochs to train for, default is 15")
    parser.add_argument("--hf-train", action='store_true',
                        help="Whether to use HuggingFace default training or custom training loop")
    parser.add_argument('--gpa-hidden-size', default=128, type=int, help='Hidden dimension for Gated Pooling Attention, '
                                                                         'default is 128')
    parser.add_argument('--freeze-lm', action='store_true', help='Freeze LM during training')
    parser.add_argument('--lm', default='T5-Base', choices=['T5-Base', 'T5-Large'], type=str, help='Backbone LM to use, '
                                                                                        'use \'T5-Base\' for T5-Medium')
    parser.add_argument('--checkpoint-frequency', default=500, type=int, help='Frequency of logging training loss')
    parser.add_argument('--lora', action='store_true', help='Perform LoRA finetuning, recommend if '
                                                            'using T5-Large backbone LM')
    parser.add_argument('--lora-dim', default=64, type=int, help='LoRA dimension')
    parser.add_argument('--lora-alpha', default=32, type=int, help='LoRA alpha')
    parser.add_argument('--lora-dropout', default=0.05, type=float, help='LoRA dropout')
    parser.add_argument('--num-workers', default=0, type=int, help='# of Workers used by Dataloader')
    parser.add_argument('--load-checkpoint', action='store_true', help='Whether to load a checkpoint from '
                                                                       'multi_frame_results folder')
    parser.add_argument('--checkpoint-file', default='T5-Medium', type=str, help='The checkpoint to load from '
                                                                                 'multi_frame_results directory')

    args = parser.parse_args()
    return args


if __name__ == '__main__':
    timestr = time.strftime("%Y%m%d-%H%M%S")
    config = params()
    
    tasks, val_tasks, test_tasks, memory_tasks = build_multitask_data(
        data_root='data',
        task_order=['perception', 'prediction', 'planning', 'behavior'],
        memory_strategy='tfidf_kmeans',
        output_root='data'
    )

    losses = []
    val_losses = []
    min_train_loss = None
    min_val_loss = None
    best_model = None
    epochs_ran = 0
    tasknumber = 0
    
    model = DriveVLMT5(config)
    model.to(device)
    print('Trainable Parameters for full model')
    print_trainable_parameters(model)

    previous_model_path = None 

    processor = T5Tokenizer.from_pretrained('google-t5/t5-base' if config.lm == 'T5-Base' else 'google-t5/t5-large')
    processor.add_tokens('<')

    if not config.hf_train:
        
        for i, (train_task, val_task, test_task) in enumerate(zip(tasks, val_tasks, test_tasks)):
            memory_dataloader = None
            print(f'------------task {tasknumber+1}-----------')
            if previous_model_path:
                teacher_model = DriveVLMT5(config)
                teacher_model.to(device)    
                teacher_model.load_state_dict(torch.load(previous_model_path))
                for param in teacher_model.parameters():
                    param.requires_grad = False  
                    
                    
               
                model.load_state_dict(torch.load(previous_model_path))

                best_model = deepcopy(model)
                print(f"Loaded model from {previous_model_path} for training on task {train_task}")

                with open(os.path.join('multi_frame_results', timestr, 'stats.json'), 'r') as f:
                    stats = json.load(f)

                min_train_loss, min_val_loss, losses, val_losses, epochs_ran = stats['min train loss'], stats[
                    'min val loss'], stats['losses'], stats['val losses'], stats['epochs']


            else:
                
                checkpoint_path = os.path.join('multi_frame_results', timestr)
                print(f'All model checkpoints and training stats will be saved in {checkpoint_path}')
                os.mkdir(os.path.join('multi_frame_results', timestr))
                
                
            train_dset = MultiFrameDataset(
                input_file=os.path.join('data', train_task),
                tokenizer=processor,
                transform=transforms.Compose([
                    transforms.Resize((224, 224)),
                    transforms.Normalize((127.5, 127.5, 127.5), (127.5, 127.5, 127.5))
                ])
            )
            val_dset = MultiFrameDataset(
                input_file=os.path.join('data', val_task),
                tokenizer=processor,
                transform=transforms.Compose([
                    transforms.Resize((224, 224)),
                    transforms.Normalize((127.5, 127.5, 127.5), (127.5, 127.5, 127.5))
                ])
            )
            test_dset = MultiFrameDataset(
                input_file=os.path.join('data', test_task),
                tokenizer=processor,
                transform=transforms.Compose([
                    transforms.Resize((224, 224)),
                    transforms.Normalize((127.5, 127.5, 127.5), (127.5, 127.5, 127.5))
                ])
            )
            
            if i > 0:  
                memory_dset = MultiFrameDataset(
                    input_file=os.path.join('data', memory_tasks[i-1]),
                    tokenizer=processor,
                    transform=transforms.Compose([
                        transforms.Resize((224, 224)),
                        transforms.Normalize((127.5, 127.5, 127.5), (127.5, 127.5, 127.5))
                    ])
                )
                memory_dataloader = DataLoader(memory_dset, shuffle=True, batch_size=config.batch_size,
                                        num_workers=config.num_workers, collate_fn=train_dset.collate_fn)
                print(f'Loaded memory dataset for task {tasknumber} from {memory_tasks[i-1]}')
            
            train_dataloader = DataLoader(train_dset, shuffle=True, batch_size=config.batch_size,
                                        num_workers=config.num_workers, collate_fn=train_dset.collate_fn)
            val_dataloader = DataLoader(val_dset, shuffle=False, batch_size=config.batch_size,
                                        num_workers=config.num_workers, collate_fn=val_dset.collate_fn)
            test_dataloader = DataLoader(test_dset, shuffle=False, batch_size=config.batch_size,
                                        num_workers=config.num_workers, collate_fn=test_dset.collate_fn)
            

                
            min_train_loss = None
            min_val_loss = None
            losses = []
            val_losses = []
            epochs_ran = 0
            tasknumber = tasknumber + 1

            if i>0:
                min_train_loss, min_val_loss = custom_train(train_dataloader,memory_dataloader,min_train_loss, min_val_loss, 
                                                        best_model, epochs_ran, config.learning_rate,tasknumber)
            else:
                min_train_loss, min_val_loss = custom_train(train_dataloader,None,min_train_loss, min_val_loss, 
                                                        best_model, epochs_ran, config.learning_rate,tasknumber)

            best_model = DriveVLMT5(config)
   
            model_path = os.path.join('multi_frame_results', timestr, f'task_{i+1}.pth')
            best_model.load_state_dict(torch.load(os.path.join('multi_frame_results', timestr, f'task_{i+1}.pth')))

            best_model.to(device)
            previous_model_path = model_path  
            
            test_loss = val_model(test_dataloader, model)
            print(f'Test Loss for task {i+1}: {test_loss}')

            statistics = [min_train_loss, min_val_loss, test_loss, tasknumber]
            save_experiment(statistics)
            
    else:
        train()

