from gridworld import GridWorldEnv
from random_agent import RandomAgent
from q_learning import QLearningAgent
from vi_agent import VI_Agent
from mc_agent import MC_Agent
from pi_agent import PI_Agent
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.gridspec import GridSpec
import sys
import io

# Configuration de l'encodage pour Windows
if sys.platform == 'win32':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

# ===========================
# CONFIGURATION GLOBALE
# ===========================
GRID_WIDTH = 10
GRID_HEIGHT = 10
MAX_EPISODES = 500
GOAL_STATES = [99]  # Coin bas-droite
OBSTACLES = [11, 12, 13, 21, 31, 41, 51, 61, 48, 58, 68, 78]
RANDOM_SEED = 42
VISUAL_DELAY = 0.1

# Configuration des éléments mobiles
MOVING_GOALS =True
MOVING_OBSTACLES = True
MOVE_PROBABILITY = 0.3

# Fixer la seed
np.random.seed(RANDOM_SEED)

# ===========================
# FONCTIONS DE VISUALISATION
# ===========================

def render_with_matplotlib(env, ax, trajectory=None, title="GridWorld"):
    """Rendu matplotlib de la grille avec trajectoire"""
    grid_height = env.grid_height
    grid_width = env.grid_width
    grid = np.zeros((grid_height, grid_width, 3))
    
    # Couleurs
    background_color = np.array([173, 216, 230])/255  # bleu clair
    agent_color = np.array([0, 255, 0])/255  # vert
    goal_color = np.array([255, 0, 0])/255  # rouge
    obstacle_color = np.array([0, 0, 0])/255  # noir
    trajectory_color = np.array([255, 255, 0])/255  # jaune
    
    grid[:, :] = background_color
    
    # Trajectoire
    if trajectory is not None:
        for state in trajectory[:-1]:
            r, c = divmod(state, grid_width)
            grid[r, c] = trajectory_color
    
    # Obstacles
    for obs in env.obstacles:
        r, c = divmod(obs, grid_width)
        grid[r, c] = obstacle_color
    
    # Goals
    for goal in env.goal_states:
        gr, gc = divmod(goal, grid_width)
        grid[gr, gc] = goal_color
    
    # Agent
    row, col = divmod(env.state, grid_width)
    grid[row, col] = agent_color
    
    ax.clear()
    ax.imshow(grid)
    ax.set_xticks(np.arange(-0.5, grid_width, 1))
    ax.set_yticks(np.arange(-0.5, grid_height, 1))
    ax.set_xticklabels([])
    ax.set_yticklabels([])
    ax.grid(color="black", linewidth=2)
    ax.set_title(title, fontsize=12, fontweight='bold')

def visualize_q_table(agent, env, ax, title="Q-Values"):
    """Visualise la Q-table sous forme de carte de chaleur"""
    q_values = np.zeros((env.grid_height, env.grid_width))
    
    for y in range(env.grid_height):
        for x in range(env.grid_width):
            state = y * env.grid_width + x
            if state in env.obstacles:
                q_values[y, x] = np.nan
            else:
                q_values[y, x] = np.max(agent.Q[state])
    
    cmap = plt.cm.coolwarm
    cmap.set_bad(color='black')
    
    ax.clear()
    im = ax.imshow(q_values, cmap=cmap, interpolation='nearest')
    plt.colorbar(im, ax=ax, label='max Q(s,a)')
    ax.set_title(title, fontsize=12, fontweight='bold')
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    
    # Annotations
    for y in range(env.grid_height):
        for x in range(env.grid_width):
            if not np.isnan(q_values[y, x]):
                ax.text(x, y, f"{q_values[y, x]:.1f}", 
                       ha='center', va='center', color='black', fontsize=8)

def plot_convergence_curves(rewards_list, steps_list, labels, title="Convergence"):
    """Trace les courbes de convergence pour plusieurs exécutions"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    window = 20
    colors = plt.cm.viridis(np.linspace(0, 1, len(rewards_list)))
    
    for idx, (rewards, steps, label) in enumerate(zip(rewards_list, steps_list, labels)):
        if len(rewards) >= window:
            rewards_smooth = np.convolve(rewards, np.ones(window)/window, mode='valid')
            steps_smooth = np.convolve(steps, np.ones(window)/window, mode='valid')
            episodes = range(len(rewards_smooth))
            
            ax1.plot(episodes, rewards_smooth, label=label, 
                    color=colors[idx], linewidth=2)
            ax2.plot(episodes, steps_smooth, label=label, 
                    color=colors[idx], linewidth=2)
    
    ax1.set_xlabel('Episodes', fontsize=11)
    ax1.set_ylabel('Reward moyen (lissé)', fontsize=11)
    ax1.set_title(f'{title} - Rewards', fontsize=12, fontweight='bold')
    ax1.legend(fontsize=9)
    ax1.grid(True, alpha=0.3)
    
    ax2.set_xlabel('Episodes', fontsize=11)
    ax2.set_ylabel('Steps moyen (lissé)', fontsize=11)
    ax2.set_title(f'{title} - Steps', fontsize=12, fontweight='bold')
    ax2.legend(fontsize=9)
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    return fig

def plot_trajectory_grid(env, trajectory, ax, title="Trajectoire"):
    """Affiche une trajectoire sur la grille"""
    grid = np.zeros((env.grid_height, env.grid_width, 3))
    
    background_color = np.array([173, 216, 230])/255
    obstacle_color = np.array([0, 0, 0])/255
    goal_color = np.array([255, 0, 0])/255
    start_color = np.array([0, 255, 0])/255
    path_color = np.array([255, 255, 0])/255
    
    grid[:, :] = background_color
    
    for obs in env.obstacles:
        r, c = divmod(obs, env.grid_width)
        grid[r, c] = obstacle_color
    
    for goal in env.goal_states:
        gr, gc = divmod(goal, env.grid_width)
        grid[gr, gc] = goal_color
    
    for state in trajectory[1:-1]:
        r, c = divmod(state, env.grid_width)
        grid[r, c] = path_color
    
    if len(trajectory) > 0:
        r, c = divmod(trajectory[0], env.grid_width)
        grid[r, c] = start_color
    
    ax.imshow(grid)
    ax.set_xticks(np.arange(-0.5, env.grid_width, 1))
    ax.set_yticks(np.arange(-0.5, env.grid_height, 1))
    ax.set_xticklabels([])
    ax.set_yticklabels([])
    ax.grid(color="black", linewidth=1)
    ax.set_title(f"{title}\nSteps: {len(trajectory)-1}", fontsize=10)

# ===========================
# FONCTIONS D'ANALYSE
# ===========================

def train_agent(agent_class, env, max_episodes=500, verbose=False):
    """Entraîne un agent et retourne les statistiques"""
    agent = agent_class(env)
    rewards_per_episode = []
    steps_per_episode = []
    trajectories = []
    
    for episode in range(max_episodes):
        state, _ = env.reset()
        done = False
        total_reward = 0
        steps = 0
        trajectory = [state]
        
        while not done and steps < 500:
            action = agent.select_action(state)
            next_state, reward, terminated, truncated, _ = env.step(action)
            
            if hasattr(agent, "update") and not isinstance(agent, MC_Agent):
                agent.update(state, action, reward, next_state)
            
            total_reward += reward
            trajectory.append(next_state)
            state = next_state
            steps += 1
            
            if terminated or truncated:
                done = True
        
        rewards_per_episode.append(total_reward)
        steps_per_episode.append(steps)
        trajectories.append(trajectory)
        
        if verbose and (episode + 1) % 50 == 0:
            avg_reward = np.mean(rewards_per_episode[-50:])
            avg_steps = np.mean(steps_per_episode[-50:])
            print(f"Episode {episode+1}/{max_episodes} - "
                  f"Avg Reward: {avg_reward:.2f} - Avg Steps: {avg_steps:.2f}")
    
    return agent, rewards_per_episode, steps_per_episode, trajectories

def analyze_grid_sizes(agent_class, grid_configs, max_episodes=300):
    """Analyse la performance sur différentes tailles de grille"""
    results = {}
    
    for width, height in grid_configs:
        print(f"\n{'='*60}")
        print(f"Testing grid size {width}x{height}...")
        print(f"{'='*60}")
        
        num_obstacles = max(1, (width + height) // 3)
        obstacles = []
        total_cells = width * height
        goal_state = total_cells - 1
        
        for i in range(num_obstacles):
            obs = np.random.randint(1, total_cells - 1)
            if obs not in obstacles and obs != 0 and obs != goal_state:
                obstacles.append(obs)
        
        env = GridWorldEnv(grid_width=width, grid_height=height,
                          goal_states=[goal_state], obstacles=obstacles)
        
        agent, rewards, steps, trajectories = train_agent(
            agent_class, env, max_episodes, verbose=True
        )
        
        results[(width, height)] = {
            'agent': agent,
            'rewards': rewards,
            'steps': steps,
            'trajectories': trajectories,
            'env': env
        }
    
    return results

def analyze_hyperparameters(agent_class, env, param_name, param_values, 
                           max_episodes=300, base_params=None):
    """
    Analyse l'impact d'un hyperparamètre sur la performance.
    
    Args:
        agent_class: Classe de l'agent à tester
        env: Environnement
        param_name: Nom du paramètre ('alpha', 'gamma', 'epsilon')
        param_values: Liste des valeurs à tester
        max_episodes: Nombre d'épisodes par test
        base_params: Paramètres de base (dict)
    """
    results = {}
    
    if base_params is None:
        base_params = {'alpha': 0.1, 'gamma': 0.99, 'epsilon': 0.1}
    
    print(f"\n{'='*60}")
    print(f"Analyse de l'impact de {param_name.upper()}")
    print(f"{'='*60}")
    
    for value in param_values:
        print(f"\nTest avec {param_name} = {value}")
        
        # Créer les paramètres pour cet agent
        current_params = base_params.copy()
        current_params[param_name] = value
        
        # Créer l'agent avec les paramètres
        if agent_class == QLearningAgent:
            agent = agent_class(env, 
                              alpha=current_params['alpha'],
                              gamma=current_params['gamma'],
                              epsilon=current_params['epsilon'])
        else:
            agent = agent_class(env)
        
        # Entraînement
        rewards_per_episode = []
        steps_per_episode = []
        
        for episode in range(max_episodes):
            state, _ = env.reset()
            done = False
            total_reward = 0
            steps = 0
            
            while not done and steps < 500:
                action = agent.select_action(state)
                next_state, reward, terminated, truncated, _ = env.step(action)
                
                if hasattr(agent, "update"):
                    agent.update(state, action, reward, next_state)
                
                total_reward += reward
                state = next_state
                steps += 1
                
                if terminated or truncated:
                    done = True
            
            rewards_per_episode.append(total_reward)
            steps_per_episode.append(steps)
        
        results[value] = {
            'rewards': rewards_per_episode,
            'steps': steps_per_episode,
            'final_avg_reward': np.mean(rewards_per_episode[-100:]),
            'final_avg_steps': np.mean(steps_per_episode[-100:])
        }
        
        print(f"  Reward moyen final: {results[value]['final_avg_reward']:.2f}")
        print(f"  Steps moyen final: {results[value]['final_avg_steps']:.2f}")
    
    return results

def plot_hyperparameter_analysis(results, param_name):
    """Visualise l'analyse des hyperparamètres"""
    fig = plt.figure(figsize=(16, 10))
    gs = GridSpec(3, 2, figure=fig, hspace=0.3, wspace=0.3)
    
    # Extraire les données
    param_values = list(results.keys())
    colors = plt.cm.viridis(np.linspace(0, 1, len(param_values)))
    
    # Subplot 1: Courbes de convergence - Rewards
    ax1 = fig.add_subplot(gs[0, 0])
    window = 20
    for idx, value in enumerate(param_values):
        rewards = results[value]['rewards']
        if len(rewards) >= window:
            rewards_smooth = np.convolve(rewards, np.ones(window)/window, mode='valid')
            ax1.plot(rewards_smooth, label=f'{param_name}={value}', 
                    color=colors[idx], linewidth=2)
    ax1.set_xlabel('Episodes')
    ax1.set_ylabel('Reward moyen (lissé)')
    ax1.set_title(f'Impact de {param_name} sur les Rewards', fontweight='bold')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Subplot 2: Courbes de convergence - Steps
    ax2 = fig.add_subplot(gs[0, 1])
    for idx, value in enumerate(param_values):
        steps = results[value]['steps']
        if len(steps) >= window:
            steps_smooth = np.convolve(steps, np.ones(window)/window, mode='valid')
            ax2.plot(steps_smooth, label=f'{param_name}={value}', 
                    color=colors[idx], linewidth=2)
    ax2.set_xlabel('Episodes')
    ax2.set_ylabel('Steps moyen (lissé)')
    ax2.set_title(f'Impact de {param_name} sur les Steps', fontweight='bold')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # Subplot 3: Performance finale - Rewards
    ax3 = fig.add_subplot(gs[1, 0])
    final_rewards = [results[v]['final_avg_reward'] for v in param_values]
    ax3.bar(range(len(param_values)), final_rewards, color=colors)
    ax3.set_xticks(range(len(param_values)))
    ax3.set_xticklabels([f'{v}' for v in param_values])
    ax3.set_xlabel(param_name)
    ax3.set_ylabel('Reward moyen final')
    ax3.set_title('Performance finale - Rewards', fontweight='bold')
    ax3.grid(True, alpha=0.3, axis='y')
    
    # Subplot 4: Performance finale - Steps
    ax4 = fig.add_subplot(gs[1, 1])
    final_steps = [results[v]['final_avg_steps'] for v in param_values]
    ax4.bar(range(len(param_values)), final_steps, color=colors)
    ax4.set_xticks(range(len(param_values)))
    ax4.set_xticklabels([f'{v}' for v in param_values])
    ax4.set_xlabel(param_name)
    ax4.set_ylabel('Steps moyen final')
    ax4.set_title('Performance finale - Steps', fontweight='bold')
    ax4.grid(True, alpha=0.3, axis='y')
    
    # Subplot 5 & 6: Boxplots pour comparaison
    ax5 = fig.add_subplot(gs[2, 0])
    rewards_data = [results[v]['rewards'][-100:] for v in param_values]
    bp1 = ax5.boxplot(rewards_data, labels=[f'{v}' for v in param_values], patch_artist=True)
    for patch, color in zip(bp1['boxes'], colors):
        patch.set_facecolor(color)
    ax5.set_xlabel(param_name)
    ax5.set_ylabel('Reward (100 derniers épisodes)')
    ax5.set_title('Distribution des Rewards', fontweight='bold')
    ax5.grid(True, alpha=0.3, axis='y')
    
    ax6 = fig.add_subplot(gs[2, 1])
    steps_data = [results[v]['steps'][-100:] for v in param_values]
    bp2 = ax6.boxplot(steps_data, labels=[f'{v}' for v in param_values], patch_artist=True)
    for patch, color in zip(bp2['boxes'], colors):
        patch.set_facecolor(color)
    ax6.set_xlabel(param_name)
    ax6.set_ylabel('Steps (100 derniers épisodes)')
    ax6.set_title('Distribution des Steps', fontweight='bold')
    ax6.grid(True, alpha=0.3, axis='y')
    
    plt.savefig(f'hyperparameter_analysis_{param_name}.png', dpi=150, bbox_inches='tight')
    return fig

def plot_multi_grid_analysis(results, agent_name):
    """Visualise l'analyse multi-grilles avec trajectoires"""
    num_grids = len(results)
    fig = plt.figure(figsize=(18, 12))
    gs = GridSpec(3, num_grids, figure=fig, hspace=0.3, wspace=0.3)
    
    # Ligne 1: Courbes combinées
    ax_reward = fig.add_subplot(gs[0, :])
    ax_steps = fig.add_subplot(gs[1, :])
    
    window = 20
    colors = plt.cm.viridis(np.linspace(0, 1, num_grids))
    
    for idx, ((width, height), data) in enumerate(results.items()):
        rewards = data['rewards']
        steps = data['steps']
        
        if len(rewards) >= window:
            rewards_smooth = np.convolve(rewards, np.ones(window)/window, mode='valid')
            steps_smooth = np.convolve(steps, np.ones(window)/window, mode='valid')
            episodes = range(len(rewards_smooth))
            
            ax_reward.plot(episodes, rewards_smooth, 
                          label=f'{width}x{height}', color=colors[idx], linewidth=2)
            ax_steps.plot(episodes, steps_smooth, 
                         label=f'{width}x{height}', color=colors[idx], linewidth=2)
    
    ax_reward.set_xlabel('Episodes', fontsize=12)
    ax_reward.set_ylabel('Reward moyen (lissé)', fontsize=12)
    ax_reward.set_title(f'{agent_name} - Convergence des Rewards', 
                       fontsize=14, fontweight='bold')
    ax_reward.legend(fontsize=10)
    ax_reward.grid(True, alpha=0.3)
    
    ax_steps.set_xlabel('Episodes', fontsize=12)
    ax_steps.set_ylabel('Steps moyen (lissé)', fontsize=12)
    ax_steps.set_title(f'{agent_name} - Convergence des Steps', 
                      fontsize=14, fontweight='bold')
    ax_steps.legend(fontsize=10)
    ax_steps.grid(True, alpha=0.3)
    
    # Ligne 3: Trajectoires finales
    for idx, ((width, height), data) in enumerate(results.items()):
        ax_traj = fig.add_subplot(gs[2, idx])
        env = data['env']
        final_trajectory = data['trajectories'][-1]
        plot_trajectory_grid(env, final_trajectory, ax_traj, f'{width}x{height}')
    
    plt.savefig(f'multi_grid_analysis_{agent_name}.png', dpi=150, bbox_inches='tight')
    return fig

def run_optimal_policy_visual(agent, env, max_steps=200):
    """Exécute et visualise la politique optimale apprise"""
    state, _ = env.reset()
    trajectory = [state]
    done = False
    total_reward = 0
    steps = 0
    
    fig, ax = plt.subplots(figsize=(8, 8))
    plt.ion()
    
    print("\n" + "="*60)
    print("EXÉCUTION DE LA POLITIQUE OPTIMALE")
    print("="*60)
    
    while not done and steps < max_steps:
        # Sélection exploitante pure
        if hasattr(agent, 'Q'):
            action = np.argmax(agent.Q[state])
        else:
            action = agent.select_action(state)
        
        next_state, reward, terminated, truncated, info = env.step(action)
        
        trajectory.append(next_state)
        total_reward += reward
        state = next_state
        steps += 1
        
        # Rendu
        render_with_matplotlib(env, ax, trajectory, 
                              title=f"Politique Optimale - Step {steps}")
        plt.draw()
        plt.pause(VISUAL_DELAY)
        
        # Affichage console (compatible Windows)
        action_names = ['UP', 'RIGHT', 'DOWN', 'LEFT']
        print(f"Step {steps}: Action={action_names[action]}, "
              f"State={next_state}, Reward={reward:.2f}")
        
        if terminated or truncated:
            done = True
    
    plt.ioff()
    plt.show()
    
    print("\n" + "="*60)
    print("RÉSULTAT FINAL")
    print("="*60)
    print(f"Nombre total de steps: {steps}")
    print(f"Récompense totale: {total_reward:.2f}")
    print(f"Succès: {'OUI' if state in env.goal_states else 'NON'}")
    print("="*60 + "\n")
    
    return trajectory, total_reward, steps

# ===========================
# FONCTION PRINCIPALE UNIFIÉE
# ===========================

def run_complete_analysis(agent_class, agent_name):
    """
    Analyse complète et unifiée combinant tous les modes:
    1. Phase optimale visuelle
    2. Visualisation Q-table
    3. Analyse multi-grilles
    4. Analyse hyperparamètres (alpha, gamma, epsilon)
    """
    print("\n" + "="*70)
    print(f"ANALYSE COMPLÈTE - {agent_name}")
    print("="*70)
    
    # ===== PHASE 1: ENTRAÎNEMENT ET POLITIQUE OPTIMALE =====
    print("\n[PHASE 1/5] Entraînement de l'agent...")
    env = GridWorldEnv(
        grid_width=GRID_WIDTH, 
        grid_height=GRID_HEIGHT,
        goal_states=GOAL_STATES, 
        obstacles=OBSTACLES,
        moving_goals=MOVING_GOALS,
        moving_obstacles=MOVING_OBSTACLES,
        move_probability=MOVE_PROBABILITY
    )
    
    agent, rewards, steps, trajectories = train_agent(
        agent_class, env, MAX_EPISODES, verbose=True
    )
    
    print("\n[PHASE 2/5] Exécution de la politique optimale...")
    trajectory, total_reward, total_steps = run_optimal_policy_visual(agent, env)
    
    # ===== PHASE 2: VISUALISATION Q-TABLE =====
    if hasattr(agent, 'Q'):
        print("\n[PHASE 3/5] Génération de la carte de Q-values...")
        fig_q, ax_q = plt.subplots(figsize=(10, 10))
        visualize_q_table(agent, env, ax_q, 
                         title=f"Q-Values finales - {agent_name}")
        plt.tight_layout()
        plt.savefig(f'q_table_{agent_name}.png', dpi=150, bbox_inches='tight')
        plt.show()
    
    # ===== PHASE 3: ANALYSE MULTI-GRILLES =====
    print("\n[PHASE 4/5] Analyse sur différentes tailles de grille...")
    grid_configs = [(3, 3), (5, 5), (7, 7), (10, 10)]
    grid_results = analyze_grid_sizes(agent_class, grid_configs, max_episodes=300)
    
    fig_grids = plot_multi_grid_analysis(grid_results, agent_name)
    plt.show()
    
    # Statistiques
    print("\n" + "="*60)
    print("STATISTIQUES MULTI-GRILLES")
    print("="*60)
    for (width, height), data in grid_results.items():
        rewards_data = data['rewards']
        steps_data = data['steps']
        print(f"\nGrille {width}x{height}:")
        print(f"  Reward moyen final (100 derniers): {np.mean(rewards_data[-100:]):.2f}")
        print(f"  Steps moyen final (100 derniers): {np.mean(steps_data[-100:]):.2f}")
        print(f"  Meilleur reward: {max(rewards_data):.2f}")
        print(f"  Meilleur steps: {min(steps_data)}")
    
    # ===== PHASE 4: ANALYSE HYPERPARAMÈTRES =====
    if agent_class == QLearningAgent:
        print("\n[PHASE 5/5] Analyse des hyperparamètres...")
        
        # Test alpha
        print("\n>>> Analyse de ALPHA <<<")
        alpha_values = [0.01, 0.05, 0.1, 0.3, 0.5]
        alpha_results = analyze_hyperparameters(
            agent_class, env, 'alpha', alpha_values, 
            max_episodes=300, base_params={'alpha': 0.1, 'gamma': 0.99, 'epsilon': 0.1}
        )
        fig_alpha = plot_hyperparameter_analysis(alpha_results, 'alpha')
        plt.show()
        
        # Test gamma
        print("\n>>> Analyse de GAMMA <<<")
        gamma_values = [0.5, 0.7, 0.9, 0.95, 0.99]
        gamma_results = analyze_hyperparameters(
            agent_class, env, 'gamma', gamma_values,
            max_episodes=300, base_params={'alpha': 0.1, 'gamma': 0.99, 'epsilon': 0.1}
        )
        fig_gamma = plot_hyperparameter_analysis(gamma_results, 'gamma')
        plt.show()
        
        # Test epsilon
        print("\n>>> Analyse de EPSILON <<<")
        epsilon_values = [0.01, 0.05, 0.1, 0.2, 0.3]
        epsilon_results = analyze_hyperparameters(
            agent_class, env, 'epsilon', epsilon_values,
            max_episodes=300, base_params={'alpha': 0.1, 'gamma': 0.99, 'epsilon': 0.1}
        )
        fig_epsilon = plot_hyperparameter_analysis(epsilon_results, 'epsilon')
        plt.show()
        
        # Résumé des meilleurs paramètres
        print("\n" + "="*60)
        print("MEILLEURS HYPERPARAMÈTRES")
        print("="*60)
        
        best_alpha = max(alpha_results.items(), 
                        key=lambda x: x[1]['final_avg_reward'])[0]
        print(f"Meilleur alpha: {best_alpha}")
        
        best_gamma = max(gamma_results.items(), 
                        key=lambda x: x[1]['final_avg_reward'])[0]
        print(f"Meilleur gamma: {best_gamma}")
        
        best_epsilon = max(epsilon_results.items(), 
                          key=lambda x: x[1]['final_avg_reward'])[0]
        print(f"Meilleur epsilon: {best_epsilon}")
    
    print("\n" + "="*70)
    print("ANALYSE COMPLÈTE TERMINÉE!")
    print("="*70)
    print("\nFichiers générés:")
    print(f"  - q_table_{agent_name}.png")
    print(f"  - multi_grid_analysis_{agent_name}.png")
    if agent_class == QLearningAgent:
        print(f"  - hyperparameter_analysis_alpha.png")
        print(f"  - hyperparameter_analysis_gamma.png")
        print(f"  - hyperparameter_analysis_epsilon.png")
    print()

# ===========================
# MAIN
# ===========================

if __name__ == "__main__":
    print("\n" + "="*70)
    print("GRIDWORLD REINFORCEMENT LEARNING - ANALYSE COMPLÈTE")
    print("="*70)
    print(f"\nConfiguration:")
    print(f"  - Grille: {GRID_WIDTH}x{GRID_HEIGHT}")
    print(f"  - Goals: {GOAL_STATES}")
    print(f"  - Obstacles: {len(OBSTACLES)} obstacles")
    print(f"  - Goals mobiles: {MOVING_GOALS}")
    print(f"  - Obstacles mobiles: {MOVING_OBSTACLES}")
    print(f"  - Episodes: {MAX_EPISODES}")
    print(f"  - Seed: {RANDOM_SEED}")
    
    # Choix de l'agent à analyser
    agent_choice = 5  # Modifier ici: 1=Random, 2=PI, 3=VI, 4=MC, 5=QLearning
    
    agents_map = {
        1: (RandomAgent, "RandomAgent"),
        2: (PI_Agent, "PolicyIteration"),
        3: (VI_Agent, "ValueIteration"),
        4: (MC_Agent, "MonteCarlo"),
        5: (QLearningAgent, "QLearning")
    }
    
    if agent_choice in agents_map:
        agent_class, agent_name = agents_map[agent_choice]
        print(f"\nAgent sélectionné: {agent_name}")
        
        # Lancer l'analyse complète
        run_complete_analysis(agent_class, agent_name)
    else:
        print(f"\nErreur: Choix d'agent invalide ({agent_choice})")
        print("Choisissez entre 1 (Random), 2 (PI), 3 (VI), 4 (MC), 5 (Q-Learning)")