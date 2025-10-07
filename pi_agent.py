import numpy as np

class PI_Agent:
    def __init__(self, env, gamma=0.9, theta=1e-6, max_iterations=1000):
        """
        Agent Policy Iteration avec calcul précis de V-values et Policy
        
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
        
        # Policy: π(s) - initialisée aléatoirement
        self.policy = np.random.randint(0, env.action_space.n, size=env.grid_size * env.grid_size)
        
        # Statistiques
        self.iterations = 0
        self.policy_stable = False
        self.policy_changes_history = []
        self.evaluation_iterations_history = []
        
        # Lancer Policy Iteration
        self._policy_iteration()

    def _get_next_state(self, state, action):
        """Calcule l'état suivant pour une action donnée"""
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
        """Calcule la récompense pour une transition"""
        if next_state in self.env.goal_states:
            return 1
        else:
            return -1

    def _policy_evaluation(self):
        """
        Policy Evaluation: Calcule V^π(s) pour la policy actuelle
        
        Répète jusqu'à convergence:
        V(s) ← Σ_s' P(s'|s,π(s))[R(s,π(s),s') + γ·V(s')]
        
        Returns:
            num_iterations: Nombre d'itérations pour converger
        """
        num_iterations = 0
        
        for _ in range(self.max_iterations):
            delta = 0
            V_old = self.V.copy()
            
            # Pour chaque état
            for state in range(self.env.grid_size * self.env.grid_size):
                # Si c'est un goal, V(s) = 0 (état terminal)
                if state in self.env.goal_states:
                    self.V[state] = 0
                    continue
                
                # Action selon la policy actuelle
                action = self.policy[state]
                next_state = self._get_next_state(state, action)
                reward = self._get_reward(state, action, next_state)
                
                # V(s) = R + γ·V(s')
                self.V[state] = reward + self.gamma * V_old[next_state]
                
                # Mise à jour du delta
                delta = max(delta, abs(V_old[state] - self.V[state]))
            
            num_iterations += 1
            
            # Vérifier convergence
            if delta < self.theta:
                break
        
        return num_iterations

    def _policy_improvement(self):
        """
        Policy Improvement: Améliore la policy en utilisant les V-values
        
        Pour chaque état:
        π(s) ← argmax_a Σ_s' P(s'|s,a)[R(s,a,s') + γ·V(s')]
        
        Returns:
            policy_changed: True si la policy a changé, False sinon
        """
        policy_changed = False
        changes_count = 0
        
        for state in range(self.env.grid_size * self.env.grid_size):
            if state in self.env.goal_states:
                continue
            
            old_action = self.policy[state]
            
            # Calculer Q(s,a) pour toutes les actions
            q_values = np.zeros(self.env.action_space.n)
            
            for action in range(self.env.action_space.n):
                next_state = self._get_next_state(state, action)
                reward = self._get_reward(state, action, next_state)
                q_values[action] = reward + self.gamma * self.V[next_state]
            
            # Stocker les Q-values
            self.Q[state] = q_values
            
            # Nouvelle action optimale
            new_action = np.argmax(q_values)
            self.policy[state] = new_action
            
            if old_action != new_action:
                policy_changed = True
                changes_count += 1
        
        return policy_changed, changes_count

    def _policy_iteration(self):
        """
        Algorithme de Policy Iteration
        
        Répète jusqu'à stabilité:
        1. Policy Evaluation: Calculer V^π
        2. Policy Improvement: π ← greedy(V)
        """
        print("=== DÉMARRAGE POLICY ITERATION ===")
        
        for iteration in range(self.max_iterations):
            # 1. Policy Evaluation
            eval_iterations = self._policy_evaluation()
            self.evaluation_iterations_history.append(eval_iterations)
            
            # 2. Policy Improvement
            policy_changed, changes_count = self._policy_improvement()
            self.policy_changes_history.append(changes_count)
            
            self.iterations = iteration + 1
            
            print(f"Itération {self.iterations}: {changes_count} changements, "
                  f"{eval_iterations} évaluations")
            
            # Vérifier stabilité
            if not policy_changed:
                self.policy_stable = True
                print(f"✓ Policy stable atteinte après {self.iterations} itérations")
                break
        
        if not self.policy_stable:
            print(f"⚠ Nombre max d'itérations atteint ({self.max_iterations})")
        
        print("=== POLICY ITERATION TERMINÉE ===\n")

    def select_action(self, state):
        """Sélectionne l'action optimale selon la policy"""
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
        print("\n=== V-VALUES (Policy Iteration) ===")
        print("Format: V^π(s) = R + γ·V^π(s')")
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
        
        print("\n=== POLICY (Policy Iteration) ===")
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
        print("\n=== Q-TABLE (Policy Iteration) ===")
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
            'policy_stable': self.policy_stable,
            'total_policy_changes': sum(self.policy_changes_history),
            'total_evaluations': sum(self.evaluation_iterations_history),
            'max_v_value': np.max(self.V),
            'min_v_value': np.min(self.V),
            'policy_changes_history': self.policy_changes_history,
            'evaluation_iterations_history': self.evaluation_iterations_history
        }

    def print_statistics(self):
        """Affiche les statistiques"""
        stats = self.get_statistics()
        print("\n=== STATISTIQUES (Policy Iteration) ===")
        print(f"Itérations: {stats['iterations']}")
        print(f"Policy stable: {'Oui' if stats['policy_stable'] else 'Non'}")
        print(f"Changements totaux: {stats['total_policy_changes']}")
        print(f"Évaluations totales: {stats['total_evaluations']}")
        print(f"V-value max: {stats['max_v_value']:.4f}")
        print(f"V-value min: {stats['min_v_value']:.4f}")
        print("=" * 40)