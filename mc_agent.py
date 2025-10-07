import numpy as np

class MC_Agent:
    def __init__(self, env, gamma=0.9, epsilon=0.1, epsilon_decay=0.995, epsilon_min=0.01):
        """
        Agent Monte Carlo avec First-Visit MC Control
        
        Args:
            env: Environnement GridWorld
            gamma: Facteur de discount (0.9 par défaut)
            epsilon: Taux d'exploration initial (0.1 par défaut)
            epsilon_decay: Facteur de décroissance d'epsilon (0.995 par défaut)
            epsilon_min: Valeur minimale d'epsilon (0.01 par défaut)
        """
        self.env = env
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_decay = epsilon_decay
        self.epsilon_min = epsilon_min
        
        # Q-values: Q(s,a)
        self.Q = np.zeros((env.grid_size * env.grid_size, env.action_space.n))
        
        # Returns: somme des retours pour chaque (s,a)
        self.returns_sum = np.zeros((env.grid_size * env.grid_size, env.action_space.n))
        
        # Count: nombre de visites pour chaque (s,a)
        self.returns_count = np.zeros((env.grid_size * env.grid_size, env.action_space.n))
        
        # V-values: V(s) = max_a Q(s,a)
        self.V = np.zeros(env.grid_size * env.grid_size)
        
        # Policy: π(s)
        self.policy = np.zeros(env.grid_size * env.grid_size, dtype=int)
        
        # Statistiques
        self.episode_count = 0
        self.total_episodes_trained = 0
        self.episodes_rewards = []
        self.episodes_lengths = []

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

    def generate_episode(self, max_steps=200):
        """
        Génère un épisode complet en suivant la policy epsilon-greedy
        
        Args:
            max_steps: Nombre maximum de steps par épisode
            
        Returns:
            episode: Liste de tuples (state, action, reward)
        """
        episode = []
        state, _ = self.env.reset()
        done = False
        steps = 0
        
        while not done and steps < max_steps:
            action = self.select_action(state)
            next_state, reward, terminated, truncated, _ = self.env.step(action)
            
            episode.append((state, action, reward))
            
            state = next_state
            steps += 1
            
            if terminated or truncated:
                done = True
        
        return episode

    def update_from_episode(self, episode):
        """
        Met à jour Q-values en utilisant First-Visit Monte Carlo
        
        Pour chaque (s,a) dans l'épisode:
        1. Calculer le retour G à partir de cette visite
        2. Moyenner les retours: Q(s,a) ← moyenne(G)
        
        Args:
            episode: Liste de tuples (state, action, reward)
        """
        # États-actions visités dans cet épisode
        sa_in_episode = set()
        
        # Parcourir l'épisode à l'envers pour calculer les retours
        G = 0  # Retour cumulé
        
        for t in range(len(episode) - 1, -1, -1):
            state, action, reward = episode[t]
            
            # Calculer le retour G_t = r_t + γ·G_{t+1}
            G = reward + self.gamma * G
            
            # First-Visit: ne mettre à jour que la première visite
            if (state, action) not in sa_in_episode:
                sa_in_episode.add((state, action))
                
                # Accumuler les retours
                self.returns_sum[state, action] += G
                self.returns_count[state, action] += 1
                
                # Mise à jour Q(s,a) = moyenne des retours
                self.Q[state, action] = self.returns_sum[state, action] / self.returns_count[state, action]
                
                # Mise à jour V(s) et policy
                self.V[state] = np.max(self.Q[state])
                self.policy[state] = np.argmax(self.Q[state])

    def update(self, episodes=500, max_steps=200):
        """
        Entraîne l'agent sur plusieurs épisodes
        
        Args:
            episodes: Nombre d'épisodes d'entraînement
            max_steps: Nombre maximum de steps par épisode
        """
        print(f"=== DÉMARRAGE MONTE CARLO TRAINING ({episodes} épisodes) ===")
        
        for episode_num in range(episodes):
            # Générer un épisode
            episode = self.generate_episode(max_steps)
            
            # Mettre à jour Q-values
            self.update_from_episode(episode)
            
            # Décroissance d'epsilon
            self.decay_epsilon()
            
            # Statistiques
            episode_reward = sum([r for _, _, r in episode])
            episode_length = len(episode)
            
            self.episodes_rewards.append(episode_reward)
            self.episodes_lengths.append(episode_length)
            self.episode_count += 1
            self.total_episodes_trained += 1
            
            # Affichage périodique
            if (episode_num + 1) % 100 == 0:
                avg_reward = np.mean(self.episodes_rewards[-100:])
                avg_length = np.mean(self.episodes_lengths[-100:])
                print(f"Épisode {episode_num + 1}/{episodes}: "
                      f"Reward moyen={avg_reward:.2f}, "
                      f"Length moyen={avg_length:.1f}, "
                      f"Epsilon={self.epsilon:.4f}")
        
        print("=== MONTE CARLO TRAINING TERMINÉ ===\n")

    def decay_epsilon(self):
        """Décroissance d'epsilon après chaque épisode"""
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

    def get_v_values(self):
        """Retourne les V-values sous forme de grille"""
        grid_size = self.env.grid_size
        return self.V.reshape(grid_size, grid_size)

    def get_q_values(self):
        """Retourne la Q-table complète"""
        return self.Q.copy()

    def get_policy(self):
        """Retourne la policy sous forme de grille"""
        grid_size = self.env.grid_size
        return self.policy.reshape(grid_size, grid_size)

    def get_visit_counts(self):
        """Retourne le nombre de visites pour chaque état-action"""
        return self.returns_count.copy()
