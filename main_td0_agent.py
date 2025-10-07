from gridworld import GridWorldEnv
from td0_linear_agent import TD0LinearAgent
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.gridspec import GridSpec
import sys
import io
import time

# Configuration de l'encodage pour Windows
if sys.platform == 'win32':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

# ===========================
# CONFIGURATION GLOBALE
# ===========================
GRID_WIDTH = 10
GRID_HEIGHT = 10
MAX_EPISODES = 1000
GOAL_STATES = [99]  # Coin bas-droite
OBSTACLES = [11, 12, 13, 21, 31, 41, 51, 61, 48, 58, 68, 78]
RANDOM_SEED = 42
VISUAL_DELAY = 0.3  # Délai pour l'animation (secondes)

# Configuration: ACTIVER les éléments mobiles
MOVING_GOALS = True
MOVING_OBSTACLES = True
MOVE_PROBABILITY = 0.3

# Hyperparamètres TD(0)
ALPHA = 0.01  # Taux d'apprentissage (plus petit pour approx. linéaire)
GAMMA = 0.99
EPSILON = 0.1

# Fixer la seed
np.random.seed(RANDOM_SEED)

# ===========================
# FONCTIONS DE FEATURES
# ===========================

def tile_coding_features(state, env, num_tilings=8, tiles_per_dim=8):
    """Tile coding pour représentation des états"""
    row, col = divmod(state, env.grid_width)
    x = col / env.grid_width
    y = row / env.grid_height
    
    feature_dim = num_tilings * tiles_per_dim * tiles_per_dim
    features = np.zeros(feature_dim)
    
    for tiling_idx in range(num_tilings):
        offset_x = (tiling_idx * 0.5) / tiles_per_dim
        offset_y = (tiling_idx * 0.3) / tiles_per_dim
        
        tile_x = int((x + offset_x) * tiles_per_dim) % tiles_per_dim
        tile_y = int((y + offset_y) * tiles_per_dim) % tiles_per_dim
        
        feature_idx = tiling_idx * tiles_per_dim * tiles_per_dim + tile_y * tiles_per_dim + tile_x
        features[feature_idx] = 1.0
    
    return features

def radial_basis_features(state, env, num_centers=16, sigma=0.3):
    """Radial Basis Functions (RBF)"""
    row, col = divmod(state, env.grid_width)
    x = col / env.grid_width
    y = row / env.grid_height
    
    grid_size = int(np.sqrt(num_centers))
    features = []
    
    for i in range(grid_size):
        for j in range(grid_size):
            cx = (i + 0.5) / grid_size
            cy = (j + 0.5) / grid_size
            dist_sq = (x - cx)**2 + (y - cy)**2
            activation = np.exp(-dist_sq / (2 * sigma**2))
            features.append(activation)
    
    return np.array(features)

def polynomial_features(state, env, degree=2):
    """Features polynomiales"""
    row, col = divmod(state, env.grid_width)
    x = col / env.grid_width
    y = row / env.grid_height
    
    features = [1.0]
    for d in range(1, degree + 1):
        for i in range(d + 1):
            j = d - i
            features.append((x ** i) * (y ** j))
    
    return np.array(features)

def combined_features(state, env):
    """Combine plusieurs types de features"""
    tile_features = tile_coding_features(state, env, num_tilings=4, tiles_per_dim=4)
    poly_features = polynomial_features(state, env, degree=2)
    
    row, col = divmod(state, env.grid_width)
    pos_features = np.array([
        col / env.grid_width,
        row / env.grid_height,
        np.abs(col - env.grid_width + 1) / env.grid_width,
        np.abs(row - env.grid_height + 1) / env.grid_height
    ])
    
    return np.concatenate([tile_features, poly_features, pos_features])

# ===========================
# FONCTIONS DE VISUALISATION
# ===========================

def render_with_matplotlib(env, ax, trajectory=None, title="GridWorld", q_values=None, current_action=None):
    """Rendu matplotlib de la grille avec trajectoire et Q-values"""
    grid_height = env.grid_height
    grid_width = env.grid_width
    grid = np.zeros((grid_height, grid_width, 3))
    
    background_color = np.array([173, 216, 230])/255
    agent_color = np.array([0, 255, 0])/255
    goal_color = np.array([255, 0, 0])/255
    obstacle_color = np.array([0, 0, 0])/255
    trajectory_color = np.array([255, 255, 0])/255
    
    grid[:, :] = background_color
    
    if trajectory is not None:
        for state in trajectory[:-1]:
            r, c = divmod(state, grid_width)
            grid[r, c] = trajectory_color
    
    for obs in env.obstacles:
        r, c = divmod(obs, grid_width)
        grid[r, c] = obstacle_color
    
    for goal in env.goal_states:
        gr, gc = divmod(goal, grid_width)
        grid[gr, gc] = goal_color
    
    row, col = divmod(env.state, grid_width)
    grid[row, col] = agent_color
    
    ax.clear()
    ax.imshow(grid)
    ax.set_xticks(np.arange(-0.5, grid_width, 1))
    ax.set_yticks(np.arange(-0.5, grid_height, 1))
    ax.set_xticklabels([])
    ax.set_yticklabels([])
    ax.grid(color="black", linewidth=2)
    
    if q_values is not None and current_action is not None:
        action_names = ['↑', '→', '↓', '←']
        q_str = f"Q-values: {' '.join([f'{action_names[i]}:{q_values[i]:.2f}' for i in range(4)])}"
        title_full = f"{title}\nAction: {action_names[current_action]} | {q_str}"
        ax.set_title(title_full, fontsize=10, fontweight='bold')
    else:
        ax.set_title(title, fontsize=12, fontweight='bold')

def visualize_value_function(agent, env, ax, title="Value Function"):
    """Visualise la fonction de valeur apprise"""
    values = np.zeros((env.grid_height, env.grid_width))
    
    for y in range(env.grid_height):
        for x in range(env.grid_width):
            state = y * env.grid_width + x
            if state in env.obstacles:
                values[y, x] = np.nan
            else:
                q_values = agent.predict_q_values(state)
                values[y, x] = np.max(q_values)
    
    cmap = plt.cm.coolwarm
    cmap.set_bad(color='black')
    
    ax.clear()
    im = ax.imshow(values, cmap=cmap, interpolation='nearest')
    plt.colorbar(im, ax=ax, label='V(s) = max Q(s,a)')
    ax.set_title(title, fontsize=12, fontweight='bold')
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    
    for y in range(env.grid_height):
        for x in range(env.grid_width):
            if not np.isnan(values[y, x]):
                ax.text(x, y, f"{values[y, x]:.1f}", 
                       ha='center', va='center', color='black', fontsize=8)

def visualize_policy_arrows(agent, env, ax, title="Politique Optimale"):
    """Visualise la politique optimale avec des flèches"""
    grid_height = env.grid_height
    grid_width = env.grid_width
    grid = np.zeros((grid_height, grid_width, 3))
    
    background_color = np.array([173, 216, 230])/255
    goal_color = np.array([255, 0, 0])/255
    obstacle_color = np.array([0, 0, 0])/255
    
    grid[:, :] = background_color
    
    for obs in env.obstacles:
        r, c = divmod(obs, grid_width)
        grid[r, c] = obstacle_color
    
    for goal in env.goal_states:
        gr, gc = divmod(goal, grid_width)
        grid[gr, gc] = goal_color
    
    ax.clear()
    ax.imshow(grid)
    
    arrow_props = {'head_width': 0.3, 'head_length': 0.2, 'fc': 'blue', 'ec': 'blue', 'lw': 2}
    
    for y in range(grid_height):
        for x in range(grid_width):
            state = y * grid_width + x
            
            if state not in env.obstacles and state not in env.goal_states:
                q_values = agent.predict_q_values(state)
                action = np.argmax(q_values)
                
                dx, dy = 0, 0
                if action == 0:  # UP
                    dy = -0.4
                elif action == 1:  # RIGHT
                    dx = 0.4
                elif action == 2:  # DOWN
                    dy = 0.4
                elif action == 3:  # LEFT
                    dx = -0.4
                
                ax.arrow(x, y, dx, dy, **arrow_props)
    
    ax.set_xticks(np.arange(-0.5, grid_width, 1))
    ax.set_yticks(np.arange(-0.5, grid_height, 1))
    ax.set_xticklabels([])
    ax.set_yticklabels([])
    ax.grid(color="black", linewidth=2)
    ax.set_title(title, fontsize=12, fontweight='bold')

def run_optimal_policy_visual(agent, env, max_steps=200):
    """Exécute et visualise la politique optimale apprise avec animation détaillée"""
    state, _ = env.reset()
    trajectory = [state]
    done = False
    total_reward = 0
    steps = 0
    
    fig = plt.figure(figsize=(16, 8))
    ax_grid = plt.subplot(1, 2, 1)
    ax_policy = plt.subplot(1, 2, 2)
    
    plt.ion()
    
    print("\n" + "="*70)
    print("EXÉCUTION DE LA POLITIQUE OPTIMALE - TD(0) LINEAR")
    print("="*70)
    print("\nLégende:")
    print("  🟩 Agent | 🟥 Goal | ⬛ Obstacle | 🟨 Trajectoire")
    print("  ↑→↓← Directions des actions\n")
    print("-"*70)
    
    while not done and steps < max_steps:
        q_values = agent.predict_q_values(state)
        action = np.argmax(q_values)
        
        action_names = ['UP   ', 'RIGHT', 'DOWN ', 'LEFT ']
        action_symbols = ['↑', '→', '↓', '←']
        
        print(f"\n{'─'*70}")
        print(f"Step {steps + 1} | État: {state} | Position: {divmod(state, env.grid_width)}")
        print(f"{'─'*70}")
        print("Q-values pour chaque action:")
        for i, (name, symbol, q_val) in enumerate(zip(action_names, action_symbols, q_values)):
            marker = ">>> " if i == action else "    "
            print(f"{marker}{symbol} {name}: {q_val:8.3f}")
        print(f"\n✓ Action choisie: {action_symbols[action]} {action_names[action]}")
        
        next_state, reward, terminated, truncated, info = env.step(action)
        
        trajectory.append(next_state)
        total_reward += reward
        steps += 1
        
        print(f"  → Nouvel état: {next_state}")
        print(f"  → Récompense: {reward:+.2f}")
        print(f"  → Récompense totale: {total_reward:+.2f}")
        
        render_with_matplotlib(env, ax_grid, trajectory, 
                              title=f"Exécution - Step {steps}",
                              q_values=q_values,
                              current_action=action)
        
        visualize_policy_arrows(agent, env, ax_policy, 
                               title="Politique Optimale (Flèches)")
        
        plt.tight_layout()
        plt.draw()
        plt.pause(VISUAL_DELAY)
        
        state = next_state
        
        if terminated or truncated:
            done = True
            if state in env.goal_states:
                print(f"\n{'='*70}")
                print("🎉 SUCCESS! L'agent a atteint le goal!")
                print(f"{'='*70}")
            else:
                print(f"\n{'='*70}")
                print("❌ Échec - Episode terminé sans atteindre le goal")
                print(f"{'='*70}")
    
    plt.ioff()
    
    print(f"\n{'='*70}")
    print("STATISTIQUES FINALES")
    print(f"{'='*70}")
    print(f"Nombre total de steps: {steps}")
    print(f"Récompense totale: {total_reward:+.2f}")
    print(f"Récompense moyenne par step: {total_reward/steps:+.3f}")
    print(f"Succès: {'OUI ✓' if state in env.goal_states else 'NON ✗'}")
    print(f"{'='*70}\n")
    
    plt.savefig('td0_optimal_policy_execution.png', dpi=150, bbox_inches='tight')
    
    print("Figure sauvegardée: td0_optimal_policy_execution.png")
    print("Appuyez sur une touche dans la fenêtre matplotlib pour fermer...")
    plt.show()
    
    return trajectory, total_reward, steps

# ===========================
# FONCTION PRINCIPALE SIMPLIFIÉE
# ===========================

def run_td0_complete_analysis():
    """Analyse complète avec TD(0) linéaire - VERSION SIMPLIFIÉE"""
    print("\n" + "="*70)
    print("ANALYSE COMPLÈTE - TD(0) LINEAR AGENT")
    print("="*70)
    
    print(f"\nConfiguration:")
    print(f"  - Grille: {GRID_WIDTH}x{GRID_HEIGHT}")
    print(f"  - Goals: {GOAL_STATES}")
    print(f"  - Obstacles: {len(OBSTACLES)} obstacles")
    print(f"  - Goals mobiles: {MOVING_GOALS}")
    print(f"  - Obstacles mobiles: {MOVING_OBSTACLES}")
    print(f"  - Episodes: {MAX_EPISODES}")
    print(f"  - Alpha: {ALPHA}, Gamma: {GAMMA}, Epsilon: {EPSILON}")
    
    env = GridWorldEnv(
        grid_width=GRID_WIDTH,
        grid_height=GRID_HEIGHT,
        goal_states=GOAL_STATES,
        obstacles=OBSTACLES,
        moving_goals=MOVING_GOALS,
        moving_obstacles=MOVING_OBSTACLES,
        move_probability=MOVE_PROBABILITY
    )
    
    # Choisir UNE fonction de features (Combined car c'est la meilleure généralement)
    print("\n[PHASE 1/4] Entraînement avec Combined Features...")
    
    feature_func = combined_features
    feature_name = "Combined Features"
    
    # Déterminer la dimension
    sample_features = feature_func(0, env)
    d = len(sample_features)
    print(f"Dimension des features: {d}")
    
    # Créer l'agent avec la fonction de features
    agent = TD0LinearAgent(
        env, 
        lambda s: feature_func(s, env),
        d=d,
        alpha=ALPHA,
        gamma=GAMMA,
        epsilon=EPSILON
    )
    
    # Entraînement
    print("\nEntraînement en cours...")
    rewards, steps = agent.train(episodes=MAX_EPISODES, verbose=True)
    
    print(f"\n✓ Entraînement terminé!")
    print(f"  Reward moyen final (100 derniers): {np.mean(rewards[-100:]):+.2f}")
    print(f"  Steps moyen final (100 derniers): {np.mean(steps[-100:]):.2f}")
    
    # Courbes de convergence
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    window = 20
    if len(rewards) >= window:
        rewards_smooth = np.convolve(rewards, np.ones(window)/window, mode='valid')
        steps_smooth = np.convolve(steps, np.ones(window)/window, mode='valid')
        episodes = range(len(rewards_smooth))
        
        ax1.plot(episodes, rewards_smooth, linewidth=2, color='blue')
        ax1.set_xlabel('Episodes', fontsize=11)
        ax1.set_ylabel('Reward moyen (lissé)', fontsize=11)
        ax1.set_title(f'{feature_name} - Rewards', fontsize=12, fontweight='bold')
        ax1.grid(True, alpha=0.3)
        
        ax2.plot(episodes, steps_smooth, linewidth=2, color='green')
        ax2.set_xlabel('Episodes', fontsize=11)
        ax2.set_ylabel('Steps moyen (lissé)', fontsize=11)
        ax2.set_title(f'{feature_name} - Steps', fontsize=12, fontweight='bold')
        ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('td0_convergence.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    # Visualisation de la fonction de valeur
    print("\n[PHASE 2/4] Visualisation de la fonction de valeur...")
    fig, ax = plt.subplots(figsize=(10, 10))
    visualize_value_function(agent, env, ax, 
                            title=f"Fonction de Valeur - {feature_name}")
    plt.tight_layout()
    plt.savefig('td0_value_function.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    # Visualisation de la politique avec flèches
    print("\n[PHASE 3/4] Visualisation de la politique optimale...")
    fig, ax = plt.subplots(figsize=(10, 10))
    visualize_policy_arrows(agent, env, ax, 
                           title=f"Politique Optimale - {feature_name}")
    plt.tight_layout()
    plt.savefig('td0_policy_arrows.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    # Exécution de la politique optimale AVEC ANIMATION
    print("\n[PHASE 4/4] Exécution animée de la politique optimale...")
    print("\n⚠️  ATTENTION: L'animation va démarrer dans 3 secondes...")
    print("   Vous verrez l'agent se déplacer dans la grille en temps réel")
    print("   avec les Q-values affichées à chaque step.\n")
    time.sleep(3)
    
    trajectory, total_reward, total_steps = run_optimal_policy_visual(agent, env)
    
    # Résumé des poids
    agent.print_weights_summary()
    
    print("\n" + "="*70)
    print("✓ ANALYSE COMPLÈTE TERMINÉE!")
    print("="*70)
    print("\nFichiers générés:")
    print("  ✓ td0_convergence.png - Courbes d'apprentissage")
    print("  ✓ td0_value_function.png - Fonction de valeur")
    print("  ✓ td0_policy_arrows.png - Politique avec flèches")
    print("  ✓ td0_optimal_policy_execution.png - Exécution optimale")
    print()

# ===========================
# MAIN
# ===========================

if __name__ == "__main__":
    run_td0_complete_analysis()