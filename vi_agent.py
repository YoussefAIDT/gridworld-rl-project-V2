import numpy as np

class VI_Agent:
    def __init__(self, env, gamma=0.9, theta=1e-6, max_iterations=1000):
        """
        Agent Value Iteration avec calcul précis de V-values et Policy
        
        Args:
            env: Environnement GridWorld
            gamma: Facteur de discount (0.9 par défaut)
            theta: Seuil de convergence (1e-6 par défaut)
            max_iterations: Nombre maximum d'itérations (1000 par défaut)
        """
        self.env = env
        self.gamma = gamma
        self.theta = theta
        self.max_iterations = max_iterations
        
        # V-values: V(s)
        self.V = np.zeros(env.grid_size * env.grid_size)
        
        # Q-values: Q(s,a)
        self.Q = np.zeros((env.grid_size * env.grid_size, env.action_space.n))
        
        # Policy: π(s)
        self.policy = np.zeros(env.grid_size * env.grid_size, dtype=int)
        
        # Statistiques
        self.iterations = 0
        self.converged = False
        self.convergence_history = []
        
        # Lancer Value Iteration
        self._value_iteration()

    def _get_next_state(self, state, action):
        """
        Calcule l'état suivant pour une action donnée
        
        Args:
            state: État courant
            action: Action à prendre (0=↑, 1=→, 2=↓, 3=←)
            
        Returns:
            next_state: État suivant
        """
        grid_size = self.env.grid_size
        row, col = divmod(state, grid_size)
        new_row, new_col = row, col
        
        if action == 0 and row > 0:  # haut
            new_row = row - 1
        elif action == 1 and col < grid_size - 1:  # droite
            new_col = col + 1
        elif action == 2 and row < grid_size - 1:  # bas
            new_row = row + 1
        elif action == 3 and col > 0:  # gauche
            new_col = col - 1
        
        next_state = new_row * grid_size + new_col
        
        # Si c'est un obstacle, on reste sur place
        if next_state in self.env.obstacles:
            next_state = state
        
        return next_state

    def _get_reward(self, state, action, next_state):
        """
        Calcule la récompense pour une transition
        
        Args:
            state: État courant
            action: Action prise
            next_state: État suivant
            
        Returns:
            reward: Récompense
        """
        if next_state in self.env.goal_states:
            return 1
        else:
            return -1

    def _value_iteration(self):
        """
        Algorithme de Value Iteration
        
        Répète jusqu'à convergence:
        1. Pour chaque état s:
           V(s) ← max_a Σ_s' P(s'|s,a)[R(s,a,s') + γ·V(s')]
        2. Extraire la policy: π(s) = argmax_a Q(s,a)
        """
        print("=== DÉMARRAGE VALUE ITERATION ===")
        
        for iteration in range(self.max_iterations):
            delta = 0
            V_old = self.V.copy()
            
            # Pour chaque état
            for state in range(self.env.grid_size * self.env.grid_size):
                # Si c'est un goal, V(s) = 0 (état terminal)
                if state in self.env.goal_states:
                    self.V[state] = 0
                    continue
                
                # Calculer Q(s,a) pour toutes les actions
                q_values = np.zeros(self.env.action_space.n)
                
                for action in range(self.env.action_space.n):
                    next_state = self._get_next_state(state, action)
                    reward = self._get_reward(state, action, next_state)
                    
                    # Q(s,a) = R(s,a,s') + γ·V(s')
                    q_values[action] = reward + self.gamma * V_old[next_state]
                
                # V(s) = max_a Q(s,a)
                self.V[state] = np.max(q_values)
                
                # Mise à jour du delta pour convergence
                delta = max(delta, abs(V_old[state] - self.V[state]))
            
            self.iterations = iteration + 1
            self.convergence_history.append(delta)
            
            # Vérifier convergence
            if delta < self.theta:
                self.converged = True
                print(f"✓ Convergence atteinte après {self.iterations} itérations (delta={delta:.6f})")
                break
        
        if not self.converged:
            print(f"⚠ Nombre max d'itérations atteint ({self.max_iterations})")
        
        # Extraire la policy optimale et Q-values
        self._extract_policy()
        print("=== VALUE ITERATION TERMINÉE ===\n")

    def _extract_policy(self):
        """
        Extrait la policy optimale à partir des V-values
        π(s) = argmax_a Q(s,a)
        """
        for state in range(self.env.grid_size * self.env.grid_size):
            if state in self.env.goal_states:
                continue
            
            # Calculer Q(s,a) pour toutes les actions
            for action in range(self.env.action_space.n):
                next_state = self._get_next_state(state, action)
                reward = self._get_reward(state, action, next_state)
                self.Q[state, action] = reward + self.gamma * self.V[next_state]
            
            # π(s) = argmax_a Q(s,a)
            self.policy[state] = np.argmax(self.Q[state])

    def select_action(self, state):
        """
        Sélectionne l'action optimale selon la policy
        
        Args:
            state: État courant
            
        Returns:
            action: Action optimale
        """
        return self.policy[state]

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

    def print_v_values(self):
        """Affiche les V-values de manière formatée"""
        v_grid = self.get_v_values()
        print("\n=== V-VALUES (Value Iteration) ===")
        print("Format: V(s) = max_a [R + γ·V(s')]")
        print("-" * (self.env.grid_size * 10))
        for i in range(self.env.grid_size):
            row_str = ""
            for j in range(self.env.grid_size):
                row_str += f"{v_grid[i,j]:7.2f} "
            print(row_str)
        print("-" * (self.env.grid_size * 10))

    def print_policy(self):
        """Affiche la policy de manière visuelle"""
        policy_grid = self.get_policy()
        actions_symbols = {0: "↑", 1: "→", 2: "↓", 3: "←"}
        
        print("\n=== POLICY (Value Iteration) ===")
        print("π(s) = argmax_a Q(s,a)")
        print("-" * (self.env.grid_size * 3))
        for i in range(self.env.grid_size):
            row_str = ""
            for j in range(self.env.grid_size):
                state = i * self.env.grid_size + j
                if state in self.env.goal_states:
                    row_str += " G "
                elif state in self.env.obstacles:
                    row_str += " X "
                else:
                    row_str += f" {actions_symbols[policy_grid[i,j]]} "
            print(row_str)
        print("-" * (self.env.grid_size * 3))

    def print_q_table(self):
        """Affiche la Q-table complète"""
        print("\n=== Q-TABLE (Value Iteration) ===")
        print("Format: Q(s, [↑, →, ↓, ←])")
        print("-" * 60)
        for state in range(self.env.grid_size * self.env.grid_size):
            row, col = divmod(state, self.env.grid_size)
            q_values = self.Q[state]
            print(f"État ({row},{col}) [s={state:2d}]: [{q_values[0]:7.2f}, {q_values[1]:7.2f}, {q_values[2]:7.2f}, {q_values[3]:7.2f}]")
        print("-" * 60)

    def get_statistics(self):
        """Retourne les statistiques"""
        return {
            'iterations': self.iterations,
            'converged': self.converged,
            'final_delta': self.convergence_history[-1] if self.convergence_history else 0,
            'max_v_value': np.max(self.V),
            'min_v_value': np.min(self.V),
            'convergence_history': self.convergence_history
        }

    def print_statistics(self):
        """Affiche les statistiques"""
        stats = self.get_statistics()
        print("\n=== STATISTIQUES (Value Iteration) ===")
        print(f"Itérations: {stats['iterations']}")
        print(f"Convergé: {'Oui' if stats['converged'] else 'Non'}")
        print(f"Delta final: {stats['final_delta']:.6f}")
        print(f"V-value max: {stats['max_v_value']:.4f}")
        print(f"V-value min: {stats['min_v_value']:.4f}")
        print("=" * 40)