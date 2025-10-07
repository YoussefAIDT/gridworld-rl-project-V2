import numpy as np

class TD0LinearAgent:
    def __init__(self, env, phi_func, d=64, alpha=0.1, gamma=0.99, epsilon=0.1):
        """
        Agent TD(0) linéaire avec approximation linéaire des Q-values
        Implémente Q(s,a) = w_a^T φ(s) pour chaque action
        
        Args:
            env: Environnement compatible Gym (GridWorld, etc.)
            phi_func: Fonction de features φ(s) -> vecteur de dimension d
            d: Dimension du vecteur de features
            alpha: Taux d'apprentissage
            gamma: Facteur de discount
            epsilon: Paramètre epsilon-greedy pour l'exploration
        """
        self.env = env
        self.phi_func = phi_func
        self.d = d
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        
        # Poids w pour chaque action (matrice n_actions x d)
        self.n_actions = env.action_space.n
        self.w = np.zeros((self.n_actions, d))
        
        # Historique
        self.avg_rewards = []
        self.avg_steps = []
    
    def predict_q_values(self, state):
        """
        Prédit les Q-values pour toutes les actions dans un état
        Q(s,a) = w_a^T φ(s)
        
        Returns:
            Array de Q-values pour chaque action
        """
        phi_s = self.phi_func(state)
        q_values = np.dot(self.w, phi_s)  # Shape: (n_actions,)
        return q_values
    
    def select_action(self, state):
        """
        Sélection d'action epsilon-greedy
        """
        if np.random.random() < self.epsilon:
            return self.env.action_space.sample()
        else:
            q_values = self.predict_q_values(state)
            return np.argmax(q_values)
    
    def update(self, state, action, reward, next_state):
        """
        Mise à jour TD(0) des poids pour une transition
        
        Args:
            state: État actuel
            action: Action prise
            reward: Récompense reçue
            next_state: État suivant
        """
        # Features
        phi_s = self.phi_func(state)
        
        # Q-value actuelle
        q_current = np.dot(self.w[action], phi_s)
        
        # Q-value suivante (max sur les actions)
        q_next_values = self.predict_q_values(next_state)
        q_next_max = np.max(q_next_values)
        
        # Erreur TD
        td_error = reward + self.gamma * q_next_max - q_current
        
        # Mise à jour des poids pour l'action prise
        self.w[action] += self.alpha * td_error * phi_s
    
    def train(self, episodes=1000, max_steps=500, verbose=True):
        """
        Entraîne l'agent sur plusieurs épisodes
        
        Args:
            episodes: Nombre d'épisodes
            max_steps: Nombre maximum de steps par épisode
            verbose: Affichage des progrès
        
        Returns:
            rewards_history, steps_history
        """
        rewards_history = []
        steps_history = []
        
        for ep in range(episodes):
            state, _ = self.env.reset()
            done = False
            total_reward = 0
            steps = 0
            
            while not done and steps < max_steps:
                action = self.select_action(state)
                next_state, reward, terminated, truncated, _ = self.env.step(action)
                
                # Mise à jour TD(0)
                self.update(state, action, reward, next_state)
                
                state = next_state
                total_reward += reward
                steps += 1
                done = terminated or truncated
            
            rewards_history.append(total_reward)
            steps_history.append(steps)
            
            if verbose and (ep + 1) % 100 == 0:
                avg_reward = np.mean(rewards_history[-100:])
                avg_steps = np.mean(steps_history[-100:])
                print(f"Épisode {ep + 1}/{episodes} — "
                      f"Reward moyen: {avg_reward:.2f}, Steps moyen: {avg_steps:.2f}")
        
        self.avg_rewards = rewards_history
        self.avg_steps = steps_history
        
        if verbose:
            print("\n=== Entraînement TD(0) linéaire terminé ===")
        
        return rewards_history, steps_history
    
    def get_weights(self):
        """Retourne la matrice de poids w"""
        return self.w.copy()
    
    def print_weights_summary(self):
        """Affiche un résumé des poids appris"""
        print("\n=== Résumé des poids du modèle ===")
        for action in range(self.n_actions):
            action_names = ['UP', 'RIGHT', 'DOWN', 'LEFT']
            print(f"Action {action_names[action]}: "
                  f"norm={np.linalg.norm(self.w[action]):.3f}, "
                  f"mean={np.mean(self.w[action]):.3f}")
        print("=" * 40)
    
    def plot_learning_curve(self):
        """
        Trace l'évolution des récompenses et steps
        """
        import matplotlib.pyplot as plt
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
        
        # Lissage
        window = 20
        if len(self.avg_rewards) >= window:
            rewards_smooth = np.convolve(self.avg_rewards, 
                                        np.ones(window)/window, mode='valid')
            steps_smooth = np.convolve(self.avg_steps, 
                                      np.ones(window)/window, mode='valid')
            episodes = range(len(rewards_smooth))
            
            ax1.plot(episodes, rewards_smooth, linewidth=2, color='blue')
            ax1.set_xlabel('Episodes')
            ax1.set_ylabel('Reward moyen (lissé)')
            ax1.set_title('Courbe d\'apprentissage — Rewards')
            ax1.grid(True, alpha=0.3)
            
            ax2.plot(episodes, steps_smooth, linewidth=2, color='green')
            ax2.set_xlabel('Episodes')
            ax2.set_ylabel('Steps moyen (lissé)')
            ax2.set_title('Courbe d\'apprentissage — Steps')
            ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('td0_linear_learning_curve.png', dpi=150, bbox_inches='tight')
        plt.show()