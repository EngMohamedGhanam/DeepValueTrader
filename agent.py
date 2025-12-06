# modules/agent.py
import torch
import numpy as np
from modules.utils import policy  # ← أهم سطر!
import os


def rl_agent_train(model, env, num_epoch, step_max, epsilon, device, memory_size, train_freq, batch_size, mode,
                   model_ast, discount_rate, criterion, optimizer, update_model_ast_freq,
                   epsilon_min, epsilon_reduce_freq, epsilon_reduce, writer, rewards, losses,
                   save_freq, checkpoint_dir, global_step_ref):

    global_step = global_step_ref[0]

    for epoch in range(num_epoch):
        state = env.reset()
        total_loss = 0.0
        total_reward = 0.0
        step = 0

        memory_states = []
        memory_actions = []
        memory_rewards = []
        memory_next_states = []
        memory_dones = []

        while step < step_max:
            action = policy(model, state, epsilon, device)  # دلوقتي شغال
            next_state, reward, info, done = env(action)

            memory_states.append(state)
            memory_actions.append(action)
            memory_rewards.append(reward)
            memory_next_states.append(next_state)
            memory_dones.append(float(done))

            if len(memory_states) > memory_size:
                memory_states.pop(0)
                memory_actions.pop(0)
                memory_rewards.pop(0)
                memory_next_states.pop(0)
                memory_dones.pop(0)

            state = next_state
            total_reward += reward
            step += 1
            global_step += 1
            global_step_ref[0] = global_step

            # تدريب
            if len(memory_states) >= batch_size and global_step % train_freq == 0:
                indices = np.random.choice(len(memory_states), batch_size, replace=False)

                batch_state = torch.FloatTensor([memory_states[i] for i in indices]).to(device)
                batch_action = torch.LongTensor([memory_actions[i] for i in indices]).to(device)
                batch_reward = torch.FloatTensor([memory_rewards[i] for i in indices]).to(device)
                batch_next = torch.FloatTensor([memory_next_states[i] for i in indices]).to(device)
                batch_done = torch.FloatTensor([memory_dones[i] for i in indices]).to(device)

                q_eval = model(batch_state).gather(1, batch_action.unsqueeze(1)).squeeze(1)

                with torch.no_grad():
                    next_actions = model(batch_next).argmax(1)
                    q_next = model_ast(batch_next).gather(1, next_actions.unsqueeze(1)).squeeze(1)
                    q_target = batch_reward + discount_rate * q_next * (1 - batch_done)

                loss = criterion(q_eval, q_target)
                total_loss += loss.item()

                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()

            # تحديث target network
            if global_step % update_model_ast_freq == 0:
                model_ast.load_state_dict(model.state_dict())

            # تقليل epsilon
            if epsilon > epsilon_min and global_step % epsilon_reduce_freq == 0:
                epsilon -= epsilon_reduce

            # طباعة
            if global_step % 500 == 0:
                print(f"global step {global_step} | reward: {total_reward:+.2f} | loss: {total_loss:.4f}")

        rewards.append(total_reward)
        losses.append(total_loss)
        print(f"EPOCH {epoch+1}/100 | Reward: {total_reward:+.2f} | Loss: {total_loss:.4f}")

        # حفظ
        if (epoch + 1) % save_freq == 0:
            os.makedirs(checkpoint_dir, exist_ok=True)
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'reward': total_reward
            }, f"{checkpoint_dir}/checkpoint_epoch_{epoch+1}.pth")

    return rewards, losses