# train.py
import torch
from modules.utils import resume
from modules.agent import rl_agent_train
from modules.environment import Environment
from tensorboardX import SummaryWriter
import yaml
import os
from modules.model import Dueling_Q_Network
from dataloader.dataset import read_data
import matplotlib.pyplot as plt

def train(env, model, config):
    device = config['device']
    model.to(device)
    model_ast = type(model)(input_size=model.input_size).to(device)

    if config['resume_checkpoint'] != 'None':
        checkpoint_path = os.path.join(os.path.dirname(__file__), config['resume_checkpoint'])
        if os.path.exists(checkpoint_path):
            resume(model, device == 'cuda', checkpoint_path)
        else:
            print(f'checkpoint: "{config["resume_checkpoint"]}" does not exist')
            print('------------------------train from scratch------------------------------------')
    else:
        print('------------------------train from scratch------------------------------------')

    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=config['learning_rate'])
    criterion = torch.nn.SmoothL1Loss()

    writer = SummaryWriter(log_dir=os.path.join(os.path.dirname(__file__), 'runs', config['checkpoint_dir']))
    global_step = [0]  # مهم: list عشان يتعدل من داخل الـ function

    rewards, losses = rl_agent_train(
        model=model,
        model_ast=model_ast,
        env=env,
        num_epoch=config['num_epoch'],
        step_max=len(env.data) - 1,
        epsilon=config['epsilon'],
        device=device,
        memory_size=config['memory_size'],
        train_freq=config['train_freq'],
        batch_size=config['batch_size'],
        mode=config['mode'],
        discount_rate=config['discount_rate'],
        criterion=criterion,
        optimizer=optimizer,
        update_model_ast_freq=config['update_model_ast_freq'],
        epsilon_min=config['epsilon_min'],
        epsilon_reduce_freq=config['epsilon_reduce_freq'],
        epsilon_reduce=config['epsilon_reduce'],
        writer=writer,
        rewards=[],
        losses=[],
        save_freq=config['save_freq'],
        checkpoint_dir=os.path.join(os.path.dirname(__file__), 'checkpoint', config['checkpoint_dir']),
        global_step_ref=global_step
    )

    return model, losses, rewards

def main(config):
    model = Dueling_Q_Network(input_size=181)  # 1 (position) + 180 (history)
    train_data, _ = read_data(
        path=r'D:\GhanamWork\project\US_Stocks\googl.us.txt',
        start_date=config['start_date'],
        split_date=config['split_date']
    )

    train_env = Environment(data=train_data, history_length=180)

    model, losses, rewards = train(train_env, model, config)

    # رسم النتايج
    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    plt.plot(rewards, label='Reward')
    plt.title('Total Reward per Epoch')
    plt.xlabel('Epoch')
    plt.ylabel('Reward')
    plt.legend()
    plt.grid()

    plt.subplot(1, 2, 2)
    plt.plot(losses, label='Loss', color='orange')
    plt.title('Loss per Epoch')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid()

    save_path = os.path.join(os.path.dirname(__file__), 'training_result.png')
    plt.savefig(save_path)
    print(f"Graph saved: {save_path}")

if __name__ == "__main__":
    config_path = os.path.join(os.path.dirname(__file__), 'config', 'config.yml')
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    print(config)
    main(config)