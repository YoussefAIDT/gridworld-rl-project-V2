# GridWorld Reinforcement Learning Project 🕹️🤖

## 📋 Description Générale

Ce projet implémente un environnement **GridWorld** configurable avec plusieurs agents de **Reinforcement Learning (RL)** pour comparer différentes approches d'apprentissage par renforcement.

Le projet est divisé en **deux parties principales** :

### 🎯 **Partie 1 : Méthodes Tabulaires Classiques**
Implémentation et comparaison des algorithmes de RL traditionnels avec des tables Q discrètes.

### 🧠 **Partie 2 : Approximation Linéaire TD(0)**
Implémentation avancée utilisant l'approximation de fonction linéaire pour des espaces d'états plus grands.

---

## 🏗️ Structure du Projet

```
RL/
│
├─ gridworld.py              # Environnement GridWorld personnalisé (Gymnasium)
│
├─ ──────────── PARTIE 1 : MÉTHODES TABULAIRES ────────────
├─ random_agent.py           # Agent Random (baseline)
├─ pi_agent.py               # Policy Iteration Agent
├─ vi_agent.py               # Value Iteration Agent
├─ mc_agent.py               # Monte Carlo Agent
├─ q_learning.py             # Q-Learning Agent
├─ main.py                   # Script principal Partie 1
│
├─ ──────────── PARTIE 2 : APPROXIMATION LINÉAIRE ─────────
├─ td0_linear_agent.py       # Agent TD(0) avec approximation linéaire
├─ main_td0_linear.py        # Script principal Partie 2
│
└─ README.md                 # Ce fichier
```

---

## 🎮 Partie 1 : Méthodes Tabulaires Classiques

### 📊 Agents Implémentés

| # | Agent | Type | Description |
|---|-------|------|-------------|
| 1 | **Random Agent** | Baseline | Choisit des actions aléatoires (référence) |
| 2 | **Policy Iteration (PI)** | Model-based | Itération sur la politique π jusqu'à convergence |
| 3 | **Value Iteration (VI)** | Model-based | Itération sur les valeurs V(s) jusqu'à convergence |
| 4 | **Monte Carlo (MC)** | Model-free | Apprentissage par épisodes complets (première visite) |
| 5 | **Q-Learning (QL)** | Model-free | Apprentissage temporel hors-ligne (off-policy) |

### 🚀 Utilisation de la Partie 1

#### Lancement rapide :
```bash
python main.py
```

#### Sélection de l'agent :
Dans `main.py`, modifiez la variable `agent_choice` :

```python
agent_choice = 5  # Choisir l'agent à tester

# Correspondance :
# 1 = Random Agent
# 2 = Policy Iteration
# 3 = Value Iteration
# 4 = Monte Carlo
# 5 = Q-Learning (recommandé)
```

### 📈 Analyse Complète Automatique

Le script `main.py` exécute automatiquement les **5 phases d'analyse** :

1. **📚 Entraînement** : Apprentissage de l'agent sur N épisodes
2. **🎬 Politique Optimale** : Visualisation animée en temps réel
3. **🗺️ Q-Table** : Carte thermique des valeurs Q (si applicable)
4. **📊 Multi-Grilles** : Test sur grilles 3x3, 5x5, 7x7, 10x10
5. **🔬 Hyperparamètres** : Analyse de α, γ, ε (Q-Learning uniquement)

### ⚙️ Configuration de l'Environnement (Partie 1)

```python
# Dans main.py
GRID_WIDTH = 10                    # Largeur de la grille
GRID_HEIGHT = 10                   # Hauteur de la grille
MAX_EPISODES = 500                 # Nombre d'épisodes d'entraînement
GOAL_STATES = [99]                 # Position du goal (coin bas-droite)
OBSTACLES = [11, 12, 13, ...]      # Liste des obstacles

# Éléments mobiles
MOVING_GOALS = True                # Goals se déplacent
MOVING_OBSTACLES = True            # Obstacles se déplacent
MOVE_PROBABILITY = 0.3             # 30% chance de mouvement/step
```

### 🎨 Visualisation

L'environnement utilise **Matplotlib** pour le rendu :

- 🟩 **Vert** : Agent
- 🟥 **Rouge** : Goal
- ⬛ **Noir** : Obstacles
- 🟨 **Jaune** : Trajectoire
- 🔵 **Bleu clair** : Cases libres

### 📁 Fichiers Générés (Partie 1)

- `q_table_AgentName.png` - Heatmap des Q-values
- `multi_grid_analysis_AgentName.png` - Comparaison multi-grilles
- `hyperparameter_analysis_alpha.png` - Impact de α
- `hyperparameter_analysis_gamma.png` - Impact de γ
- `hyperparameter_analysis_epsilon.png` - Impact de ε

---

## 🧠 Partie 2 : Approximation Linéaire TD(0)

### 🎯 Objectif

Utiliser l'**approximation de fonction linéaire** pour apprendre des politiques dans des environnements avec des espaces d'états plus grands, où les tables Q deviennent impraticables.

### 🔑 Principe

Au lieu de stocker Q(s,a) dans une table, on approxime :

```
Q(s,a) = w_a^T · φ(s)
```

Où :
- `w_a` : Vecteur de poids pour l'action a
- `φ(s)` : Vecteur de features extraites de l'état s

### 🎨 Fonctions de Features Implémentées

1. **Tile Coding** : Grilles multiples décalées (512 dim)
2. **Radial Basis Functions (RBF)** : Centres gaussiens (16 dim)
3. **Polynomial** : Features polynomiales de degré 2 (10 dim)
4. **Combined** : Combinaison de Tile Coding + Polynomial + Position (74 dim) ⭐

### 🚀 Utilisation de la Partie 2

```bash
python main_td0_linear.py
```

Le script exécute automatiquement les **4 phases** :

1. **📚 Entraînement** : Apprentissage TD(0) avec Combined Features
2. **🗺️ Fonction de Valeur** : Heatmap V(s) = max Q(s,a)
3. **➡️ Politique avec Flèches** : Visualisation des directions optimales
4. **🎬 Exécution Animée** : Visualisation en temps réel avec Q-values

### ⚙️ Configuration (Partie 2)

```python
# Dans main_td0_linear.py
GRID_WIDTH = 10
GRID_HEIGHT = 10
MAX_EPISODES = 1000                # Plus d'épisodes pour convergence
GOAL_STATES = [99]
OBSTACLES = [11, 12, 13, ...]

# Hyperparamètres TD(0)
ALPHA = 0.01                       # Taux d'apprentissage (plus petit)
GAMMA = 0.99                       # Facteur de discount
EPSILON = 0.1                      # Exploration epsilon-greedy

# Éléments mobiles (activés)
MOVING_GOALS = True
MOVING_OBSTACLES = True
MOVE_PROBABILITY = 0.3
```

### 🎬 Visualisation Animée Détaillée

L'exécution optimale affiche en temps réel :

```
──────────────────────────────────────────────────────────────────────
Step 5 | État: 23 | Position: (2, 3)
──────────────────────────────────────────────────────────────────────
Q-values pour chaque action:
    ↑ UP   :    2.456
>>> → RIGHT:    3.789  ← Action choisie
    ↓ DOWN :    1.234
    ← LEFT :    0.987

✓ Action choisie: → RIGHT
  → Nouvel état: 24
  → Récompense: -0.01
  → Récompense totale: -0.05
```

### 📁 Fichiers Générés (Partie 2)

- `td0_convergence.png` - Courbes d'apprentissage
- `td0_value_function.png` - Heatmap de la fonction de valeur
- `td0_policy_arrows.png` - Politique avec flèches directionnelles
- `td0_optimal_policy_execution.png` - Frame finale de l'animation

---

## 📊 Comparaison des Deux Approches

| Critère | Partie 1 : Tabulaire | Partie 2 : TD(0) Linéaire |
|---------|---------------------|---------------------------|
| **Espace d'états** | Petit/Moyen (≤ 10×10) | Grand (extensible) |
| **Mémoire** | O(|S| × |A|) | O(d × |A|) |
| **Convergence** | Garantie (VI, PI) | Approximation |
| **Généralisation** | Aucune | Forte (features) |
| **Éléments mobiles** | Difficile | Mieux adapté |
| **Complexité** | Simple | Feature engineering |

---

## 🛠️ Dépendances

```bash
pip install gymnasium numpy matplotlib
```

### Versions recommandées :
- `gymnasium >= 0.29.0`
- `numpy >= 1.24.0`
- `matplotlib >= 3.7.0`

---

## 🎓 Concepts Clés de RL Couverts

### Partie 1 (Tabulaire)
- ✅ **Programmation Dynamique** : VI, PI
- ✅ **Monte Carlo** : Apprentissage par épisodes
- ✅ **Temporal Difference** : Q-Learning
- ✅ **Exploration vs Exploitation** : ε-greedy
- ✅ **On-policy vs Off-policy**

### Partie 2 (Approximation)
- ✅ **Approximation de Fonction** : Q(s,a) = w^T φ(s)
- ✅ **Feature Engineering** : Tile Coding, RBF, Polynomial
- ✅ **TD(0) Linéaire** : Mise à jour des poids
- ✅ **Environnements Non-Stationnaires** : Goals/Obstacles mobiles
- ✅ **Scalabilité** : Espaces d'états continus/grands

---

## 🔧 Personnalisation

### Modifier la grille :
```python
GRID_WIDTH = 15
GRID_HEIGHT = 15
GOAL_STATES = [224]  # Coin bas-droite
OBSTACLES = [33, 34, 35, 48, 63, ...]  # Personnalisez vos obstacles
```

### Ajouter une nouvelle fonction de features (Partie 2) :
```python
def my_custom_features(state, env):
    row, col = divmod(state, env.grid_width)
    # Votre logique ici
    features = [row, col, row**2, col**2, row*col]
    return np.array(features)
```

### Ajuster la difficulté :
```python
# Plus difficile
MOVING_GOALS = True
MOVING_OBSTACLES = True
MOVE_PROBABILITY = 0.5  # Plus de mouvement

# Plus facile
MOVING_GOALS = False
MOVING_OBSTACLES = False
```

---

## 📈 Résultats Attendus

### Partie 1 : Q-Learning (environnement statique)
- **Convergence** : ~300 épisodes
- **Reward final** : ~+9.5
- **Steps moyen** : ~18-25 steps

### Partie 2 : TD(0) Linear (environnement dynamique)
- **Convergence** : ~800 épisodes
- **Reward final** : ~+9.0
- **Steps moyen** : ~20-30 steps

---

## 🎯 Recommandations d'Utilisation

### Pour débuter :
1. Lancez `main.py` avec **Q-Learning** (agent 5)
2. Désactivez les éléments mobiles pour une convergence rapide
3. Observez la Q-table et les trajectoires

### Pour l'avancé :
1. Lancez `main_td0_linear.py`
2. Activez les éléments mobiles
3. Comparez les différentes fonctions de features
4. Analysez l'impact des hyperparamètres

---

## 📚 Références

- **Sutton & Barto** - *Reinforcement Learning: An Introduction* (2018)
- **Gymnasium Documentation** - https://gymnasium.farama.org/
- **Tile Coding** - Rich Sutton's original implementation
- **Linear Function Approximation** - Chapter 9, Sutton & Barto

---

## 👨‍💻 Auteur

Projet développé dans le cadre de l'apprentissage du Reinforcement Learning.

---

## 📝 License

MIT License - Free to use and modify

---

## 🚀 Prochaines Améliorations Possibles

- [ ] Deep Q-Network (DQN)
- [ ] Actor-Critic Methods
- [ ] Policy Gradient (REINFORCE)
- [ ] Multi-agent GridWorld
- [ ] 3D GridWorld avec PyGame
- [ ] Reward shaping avancé

---

## 💡 Conseils pour Obtenir de Bons Résultats

### Partie 1 (Tabulaire)
```python
# Q-Learning optimisé
ALPHA = 0.1      # Taux d'apprentissage
GAMMA = 0.99     # Discount factor
EPSILON = 0.1    # Exploration
MAX_EPISODES = 500
```

### Partie 2 (TD(0) Linéaire)
```python
# Pour environnements dynamiques
ALPHA = 0.01     # Plus petit pour stabilité
GAMMA = 0.99
EPSILON = 0.1
MAX_EPISODES = 1000  # Plus d'épisodes
VISUAL_DELAY = 0.3   # Vitesse d'animation
```

---

**🎉 Bon apprentissage et expérimentation !**