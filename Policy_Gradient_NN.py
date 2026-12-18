from ControlProblem import OCP
from NN import Neural_Network_One_Layer
import numpy as np

# Simulation einer Episode basierend auf der aktuellen Policy
def simulate_epoch(
        Environment, 
        Policy, 
        initial_state = 0.0,
        sigma = 0.0, 
        deterministic=False):
    N = Environment.N
    trajectory = np.zeros(N + 1)
    time_grid  = np.zeros(N + 1)
    actions    = np.zeros(N)
    rewards    = np.zeros(N + 1)

    # Für das allgemeine Problem: mit x0  beliebig
    trajectory[0] = initial_state
    time_grid[0]  = 0.0

    for step in range(N):
        # Policy Auswertung + Exploration
        #---------------------------------------------------------
        mu = Policy.ForwardPass(
            np.array(
                [
                    time_grid[step], trajectory[step]
                ]
                )
            )[0]
        if deterministic == True:
            u = mu
        else:
            u = np.clip(
                np.random.normal(mu, sigma), 
                -10, 
                10
                )
        #---------------------------------------------------------
        actions[step] = u
        rewards[step] = Environment.direct_reward(trajectory[step], u)
        trajectory[step + 1] = Environment.get_next_state(trajectory[step], u)
        time_grid[step + 1] = time_grid[step] + Environment.h

    rewards[N] = Environment.terminal_reward(trajectory[N])
    return trajectory, time_grid, actions, rewards

# Ausgabe des Zielfunktionals basierend auf den aktuellen Rewards
def episode_cost(rewards):
    return -float(np.sum(rewards))


def evaluate_policy(Environment, Policy , initial_state = 0.0):
    (traj,
    _, 
    actions, 
    rewards) = simulate_epoch(
        Environment, 
        Policy, 
        initial_state ,
        deterministic=True)
    return traj, actions, episode_cost(rewards)

# Update der Policy Parameter mittels Reinforce
def train_step(
        Environment, 
        Policy, 
        sigma, 
        alpha, 
        initial_state =0.0, 
        clip=100.0):
    N = Environment.N

    # Simulation einer Trajektorie
    #--------------------------------------------------
    (trajectory, 
    time_grid,
    actions, 
    rewards) = simulate_epoch(Environment, Policy, initial_state, sigma)
    R = np.zeros(N + 1)
    running = 0.0

    # Rewards ab Zeitpunkt i bis zum Ende
    for i in range(N, -1, -1):
        running += rewards[i]
        R[i] = running

    # Gradientenschaetzung
    grad = np.zeros(Policy.parameter_dim)
    for k in range(N):
        # pi = 1/(sqrt(2pi)*sigma)* exp[-(u - mu)^2/(2*sigma^2)] 
        # -> log pi = -0.5*log(2pi*sigma^2) - (u - mu_theta)^2/(2*sigma^2)
        # grad_theta log(pi) = (u - mu) / sigma^2 * (dmu/dtheta)
        # dmu/dtheta = Backpropagation des NN
        mu = Policy.ForwardPass(np.array([time_grid[k], trajectory[k]]))[0]
        dmu_dtheta = Policy.Backpropagation(np.array([time_grid[k], trajectory[k]]))
        grad_logp = (actions[k] - mu) / sigma**2 * dmu_dtheta
        grad += R[k] * grad_logp

    # Parameterupdate
    new_params = np.clip(Policy.get_parameters() + alpha * grad, -clip, clip)
    Policy.set_parameters(new_params)
    return episode_cost(rewards)

# Update mittels SVG
def train_step_pathwise(
        Environment, 
        Policy, 
        sigma,                      # Explorations Rauschen
        alpha,                      # Lernrate    
        initial_state = 0.0, 
        clip=10.0):
    
    N = Environment.N
    h = Environment.h

    # Forward Pass:
    #----------------------------------------------------------------------------
    trajectory = np.zeros(N + 1)
    time_grid  = np.zeros(N + 1)
    actions    = np.zeros(N)
    mu_x_hist  = np.zeros(N)        # dmu/dx an (t_k, x_k)
    rewards    = np.zeros(N + 1)

    trajectory[0] = initial_state
    time_grid[0]  = 0.0

    for k in range(N):
        # mu(ti,xi) = NN
        mu  = Policy.ForwardPass(np.array([time_grid[k], trajectory[k]]))[0]

        # u -> N(mu,sigma^2) bzw. wenn sigma = 0 dann u=mu
        #---------------------------------------------------------
        if sigma == 0.0:
            u = np.clip(mu,-clip,clip)
        else:
            u = np.clip(np.random.normal(mu, sigma), -clip, clip)
        actions[k] = u

        # Sensitivitaet dmu/dx 
        mu_x_hist[k] = Policy.sensitivities(
            np.array(
                [
                    time_grid[k], 
                    trajectory[k]
                ]
            )
            )[1]

        # Interaktion mit der Umgebung
        #----------------------------------------------------------------------
        rewards[k] = Environment.direct_reward(trajectory[k], u)
        trajectory[k+1] = Environment.get_next_state(trajectory[k], u)
        time_grid[k+1] = time_grid[k] + h

    rewards[N] = Environment.terminal_reward(trajectory[N])

    # Backward Pass: Lösen der allgemeinen adjungierten
    #-----------------------------------------------------------------------
    p = np.zeros(N + 1)
    p[N] = Environment.transversality_condition(trajectory[N])  

    for k in range(N - 1, -1, -1):
        L_u  = Environment.L_u(trajectory[k],actions[k])
        L_x  = Environment.L_x(trajectory[k],actions[k])
        f_x  = Environment.f_x(trajectory[k],actions[k])
        f_u  = Environment.f_u(trajectory[k],actions[k])
        mu_x = mu_x_hist[k]
        # p'= -(L_x + L_u dmu/dx) - (f_x + f_u dmu/dx) * p
        p[k] = p[k + 1] + h * (
            (L_x + L_u * mu_x) + (f_x + f_u * mu_x) * p[k + 1]
            )

    # Gradient:
    grad = np.zeros(Policy.parameter_dim)
    for k in range(N):
        # L(x,u) = x+u^2 -> L_u = 2u, L_x = 1
        f_u  = Environment.f_u(trajectory[k],actions[k])
        L_u  = Environment.L_u(trajectory[k],actions[k])
        # nabla J = E[int_0^T dmu/dtheta * (L_u + p*f_u) dt]
        grad += h * (L_u + p[k] * f_u) * Policy.Backpropagation(
            np.array([time_grid[k], trajectory[k]]))

    # Update Schritt
    #--------------------------------------------------------------------------
    new_params = np.clip(Policy.get_parameters() - alpha * grad, -clip, clip)
    Policy.set_parameters(new_params)

    return episode_cost(rewards)   

# DPG -----------------------------------------------------------------------------
#
#
class DPG_Agent:
    def __init__(self, Environment, dim_state = 1):
        s = dim_state + 2
        a = dim_state + 1
        self.actor          = Neural_Network_One_Layer(20, a, 1)
        self.critic         = Neural_Network_One_Layer(20, s ,1)   
        self.actor_target   = Neural_Network_One_Layer(20, a, 1)
        self.critic_target  = Neural_Network_One_Layer(20, s, 1)
        self.buffer = []
        self.batch_size = 20
        self.tau = 0.001
        self.Environment = Environment
        self.learning_rate_critic = 1e-3
        self.learning_rate_actor = 1e-3

    def train_step(self, initial_state = 0.0, sigma = 0.1):

        # Trajektorie in der echten Umgebung
        #-----------------------------------------------------
        traj, t_grid, actions, rewards = simulate_epoch(
            self.Environment, 
            self.actor, 
            sigma=sigma, 
            initial_state= initial_state
        )

        # Abspeichern der Trajektorie
        for k in range(len(actions)):
            self.buffer.append(
                (
                    t_grid[k], 
                    traj[k], 
                    actions[k],
                    rewards[k], 
                    t_grid[k+1], 
                    traj[k+1],
                    k == len(actions)-1 # Prüft Endzeitpunkt
                )
            )

        if len(self.buffer) < self.batch_size:
            return   # zu wenig Daten — noch keine Updates

        buffer_arr = np.array(self.buffer)          
        idx = np.random.choice(
            len(self.buffer), 
            self.batch_size, 
            replace=False
            )
        self.batch = buffer_arr[idx]                    # (batch_size,7)       

        # Daten extrahieren: 
        #-----------------------------------------------------------------
        s_batch = self.batch[:, 0:2]                    # (t, x)
        a_batch = self.batch[:, 2]                      # (a)
        r_batch = self.batch[:, 3]                      # (r)
        s_next_batch = self.batch[:, 4:6]               # (t_next, x_next)
        done_batch = self.batch[:, 6]                   # done 

        # Anlegen der Arrays zum Speichern:
        grad_phi = np.zeros(self.critic.parameter_dim)  # (dim_NN ,)
        grad_theta = np.zeros(self.actor.parameter_dim) # (dim_NN ,)

        # Q(s,a) = r + Q(s',a') -> y = Q(s,a)
        for i in range(self.batch_size):

            # a' = u(t',x') -> Predicted action nach Policy (target)
            a_next = self.actor_target.ForwardPass(
                np.array(
                [
                    s_next_batch[i, 0],         # time
                    s_next_batch[i, 1]          # state
                ]
                )
                )[0]   

            # q' = Q(s',a') -> Predicted Kosten bei action a' (target)
            q_next = self.critic_target.ForwardPass(
                np.array(
                    [
                        s_next_batch[i, 0],     # time
                        s_next_batch[i, 1],     # state
                        a_next                  # action
                    ]
                    )
                )[0]

            # y = r + q' (basierend auf target)
            y = r_batch[i] + (1 - done_batch[i]) * q_next

            # q = Q(s,a)
            q = self.critic.ForwardPass(
                np.array(
                    [
                        s_batch[i, 0],          # time
                        s_batch[i, 1],          # state
                        a_batch[i]
                    ]
                    )
                )[0] 

            # dq/dphi
            grad_Q = self.critic.Backpropagation(
                np.array(
                    [
                        s_batch[i,0], 
                        s_batch[i,1], 
                        a_batch[i]
                    ]
                    )
                )
            
            # L(phi) = 1/B sum (y- Q(phi))^2 
            # -> L' = 2/B sum_i (y - Q(phi)) * dq/dphi
            grad_phi += (2 * (q - y) / self.batch_size) * grad_Q

        #  Gradientenschritt
        self.critic.set_parameters(
            self.critic.get_parameters() - self.learning_rate_critic * grad_phi
        )

        # d/dtheta J = E[d/da Q(s,a) * d/dtheta actor]
        for i in range(self.batch_size):

            a = self.actor.ForwardPass(
                np.array(
                    [
                        s_batch[i,0], 
                        s_batch[i,1]
                    ]
                    )
            )[0]   

            # dQ/da Gradient von Q nach a: nabla Q = [Q_t , Q_x , Q_a] 
            grad_input = self.critic.sensitivities(
                np.array(
                    [
                        s_batch[i,0], 
                        s_batch[i,1],
                        a
                    ]
                    )
                )
            grad_a = grad_input[2] 

            # Gradient von u nach theta
            grad_u = self.actor.Backpropagation(
                np.array(
                    [
                        s_batch[i,0], 
                        s_batch[i,1]
                    ]
                    )
            )
            grad_theta += (grad_a * grad_u) * 1/self.batch_size

        self.actor.set_parameters(
            self.actor.get_parameters() + self.learning_rate_actor * grad_theta
        )

        # Aktualisieren der Netzwerke
        #-------------------------------------------------------------------------------
        self.critic_target.set_parameters(
            self.tau * self.critic.get_parameters() + (1 - self.tau) * self.critic_target.get_parameters()
            )
        self.actor_target.set_parameters(
            self.tau * self.actor.get_parameters() + (1 - self.tau) * self.actor_target.get_parameters()
            )
