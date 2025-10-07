import numpy as np

class QLearningAgent:
    def __init__(self, env, gamma=0.9, alpha=0.1, epsilon=0.1, epsilon_decay=0.995, epsilon_min=0.01):
        """
        Agent Q-Learning avec calcul de V-values et epsilon decay
        Compatible avec grilles rectangulaires (grid_width x grid_height)
        
        Args:
            env: Environnement GridWorld
            gamma: Facteur de discount (0.9 par défaut)
            alpha: Taux d'apprentissage (0.1 par défaut)
            epsilon: Taux d'exploration initial (0.1 par défaut)
            epsilon_decay: Facteur de décroissance d'epsilon (0.995 par défaut)
            epsilon_min: Valeur minimale d'epsilon (0.01 par défaut)
        """
        self.env = env
        self.gamma = gamma
        self.alpha = alpha
        self.epsilon = epsilon
        self.epsilon_decay = epsilon_decay
        self.epsilon_min = epsilon_min
        
        # Dimensions de la grille
        self.grid_width = env.grid_width
        self.grid_height = env.grid_height
        self.n_states = self.grid_width * self.grid_height
        
        # Q-table: Q(s,a)
        self.Q = np.zeros((self.n_states, env.action_space.n))
        
        # V-values: V(s) = max_a Q(s,a)
        self.V = np.zeros(self.n_states)
        
        # Policy: π(s) = argmax_a Q(s,a)
        self.policy = np.zeros(self.n_states, dtype=int)
        
        # Statistiques d'apprentissage
        self.episode_count = 0
        self.update_count = 0
        self.total_reward = 0

    def select_action(self, state):
        """
        Sélection d'action avec stratégie epsilon-greedy
        
        Args:
            state: État courant
            
        Returns:
            action: Action sélectionnée
        """
        if np.random.rand() < self.epsilon:
            return np.random.choice(self.env.action_space.n)  # exploration
        else:
            return np.argmax(self.Q[state])  # exploitation

    def update(self, state, action, reward, next_state):
        """
        Mise à jour de Q-learning avec calcul de TD-error
        
        Formule: Q(s,a) ← Q(s,a) + α[r + γ·max_a' Q(s',a') - Q(s,a)]
        
        Args:
            state: État courant
            action: Action prise
            reward: Récompense reçue
            next_state: État suivant
        """
        # Meilleure valeur Q pour l'état suivant
        best_next = np.max(self.Q[next_state])
        
        # TD-error (Temporal Difference error)
        td_error = reward + self.gamma * best_next - self.Q[state, action]
        
        # Mise à jour Q-value
        self.Q[state, action] += self.alpha * td_error
        
        # Mise à jour V-value pour cet état
        self.V[state] = np.max(self.Q[state])
        
        # Mise à jour policy (politique greedy)
        self.policy[state] = np.argmax(self.Q[state])
        
        # Compteur de mises à jour
        self.update_count += 1
        self.total_reward += reward

    def decay_epsilon(self):
        """
        Décroissance d'epsilon après chaque épisode
        epsilon = max(epsilon_min, epsilon * epsilon_decay)
        """
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)
        self.episode_count += 1

    def get_v_values(self):
        """
        Retourne les V-values sous forme de grille
        
        Returns:
            v_grid: Matrice grid_height x grid_width des V-values
        """
        v_grid = self.V.reshape(self.grid_height, self.grid_width)
        return v_grid

    def get_q_values(self):
        """
        Retourne la Q-table complète
        
        Returns:
            Q: Matrice (n_states, n_actions) des Q-values
        """
        return self.Q.copy()

    def get_policy(self):
        """
        Retourne la policy sous forme de grille
        
        Returns:
            policy_grid: Matrice grid_height x grid_width des actions optimales
        """
        policy_grid = self.policy.reshape(self.grid_height, self.grid_width)
        return policy_grid

    def print_v_values(self):
        """
        Affiche les V-values de manière formatée
        """
        v_grid = self.get_v_values()
        print("\n=== V-VALUES ===")
        print(f"Grille {self.grid_width}x{self.grid_height}")
        print("Format: V(s) = max_a Q(s,a)")
        print("-" * (self.grid_width * 10))
        for i in range(self.grid_height):
            row_str = ""
            for j in range(self.grid_width):
                row_str += f"{v_grid[i,j]:7.2f} "
            print(row_str)
        print("-" * (self.grid_width * 10))

    def print_policy(self):
        """
        Affiche la policy de manière visuelle
        Actions: 0=↑, 1=→, 2=↓, 3=←
        """
        policy_grid = self.get_policy()
        actions_symbols = {0: "↑", 1: "→", 2: "↓", 3: "←"}
        
        print("\n=== POLICY ===")
        print(f"Grille {self.grid_width}x{self.grid_height}")
        print("π(s) = argmax_a Q(s,a)")
        print("-" * (self.grid_width * 3))
        for i in range(self.grid_height):
            row_str = ""
            for j in range(self.grid_width):
                state = i * self.grid_width + j
                # Vérifier si c'est un goal ou obstacle
                if state in self.env.goal_states:
                    row_str += " G "
                elif state in self.env.obstacles:
                    row_str += " X "
                else:
                    row_str += f" {actions_symbols[policy_grid[i,j]]} "
            print(row_str)
        print("-" * (self.grid_width * 3))

    def print_q_table(self):
        """
        Affiche la Q-table complète de manière formatée
        """
        print("\n=== Q-TABLE ===")
        print(f"Grille {self.grid_width}x{self.grid_height}")
        print("Format: Q(s, [↑, →, ↓, ←])")
        print("-" * 60)
        for state in range(self.n_states):
            row, col = divmod(state, self.grid_width)
            q_values = self.Q[state]
            print(f"État ({row},{col}) [s={state:2d}]: [{q_values[0]:7.2f}, {q_values[1]:7.2f}, {q_values[2]:7.2f}, {q_values[3]:7.2f}]")
        print("-" * 60)

    def get_statistics(self):
        """
        Retourne les statistiques d'apprentissage
        
        Returns:
            dict: Dictionnaire contenant les statistiques
        """
        return {
            'episodes': self.episode_count,
            'updates': self.update_count,
            'epsilon': self.epsilon,
            'total_reward': self.total_reward,
            'avg_reward_per_update': self.total_reward / max(1, self.update_count),
            'max_v_value': np.max(self.V),
            'min_v_value': np.min(self.V),
            'grid_size': f"{self.grid_width}x{self.grid_height}",
            'n_states': self.n_states
        }

    def print_statistics(self):
        """
        Affiche les statistiques d'apprentissage
        """
        stats = self.get_statistics()
        print("\n=== STATISTIQUES ===")
        print(f"Grille: {stats['grid_size']}")
        print(f"États: {stats['n_states']}")
        print(f"Épisodes: {stats['episodes']}")
        print(f"Mises à jour: {stats['updates']}")
        print(f"Epsilon actuel: {stats['epsilon']:.4f}")
        print(f"Récompense totale: {stats['total_reward']:.2f}")
        print(f"Récompense moyenne/update: {stats['avg_reward_per_update']:.4f}")
        print(f"V-value max: {stats['max_v_value']:.4f}")
        print(f"V-value min: {stats['min_v_value']:.4f}")
        print("=" * 30)

    def calculate_bellman_error(self):
        """
        Calcule l'erreur de Bellman pour mesurer la convergence
        Erreur = Σ_s |V(s) - max_a Q(s,a)|
        
        Returns:
            bellman_error: Erreur de Bellman totale
        """
        v_from_q = np.max(self.Q, axis=1)
        bellman_error = np.sum(np.abs(self.V - v_from_q))
        return bellman_error

    def reset_statistics(self):
        """
        Réinitialise les statistiques (utile pour nouveau training)
        """
        self.episode_count = 0
        self.update_count = 0
        self.total_reward = 0

    def visualize_q_values_heatmap(self):
        """
        Crée une visualisation heatmap des Q-values pour chaque action
        Retourne 4 grilles (une par action)
        """
        import matplotlib.pyplot as plt
        
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        actions = ['↑ (Haut)', '→ (Droite)', '↓ (Bas)', '← (Gauche)']
        
        for idx, (ax, action_name) in enumerate(zip(axes.flat, actions)):
            q_grid = self.Q[:, idx].reshape(self.grid_height, self.grid_width)
            im = ax.imshow(q_grid, cmap='viridis', aspect='auto')
            ax.set_title(f'Q-values pour action: {action_name}')
            ax.set_xlabel('Largeur (X)')
            ax.set_ylabel('Hauteur (Y)')
            
            # Ajouter les valeurs dans chaque case
            for i in range(self.grid_height):
                for j in range(self.grid_width):
                    text = ax.text(j, i, f'{q_grid[i, j]:.2f}',
                                 ha="center", va="center", color="white", fontsize=8)
            
            plt.colorbar(im, ax=ax)
        
        plt.suptitle(f'Q-Learning - Heatmap des Q-values ({self.grid_width}x{self.grid_height})', 
                     fontsize=14, fontweight='bold')
        plt.tight_layout()
        return fig