import numpy as np
from NN import Neural_ODE_MLP

class OCP:
# min \int_0^1 (x + u^2) dt + x(1)^2
# x' = x + u + 1, x(0) = 0
    def __init__(self, N=100):
        self.N = N
        self.T = 1
        self.h = self.T / N
        self.t = np.linspace(0, self.T, N + 1)
        self.u = np.zeros(N) 
        self.x = np.zeros(N+1)  
        self.J_numerical = 0.0
        self.J_ANALYTICAL = 0.7563803822928464
        self.Space_Dimension = 2
        self.dynamic_learned = False

    # Einlesen der Daten und lernen der Dynamik
    # dazu anlegen des NN und trainingsschritt
    def learn_dynamics(
            self,
            trainin_episodes,
            path,
            layers = 20,
            method = 'adjoint'):
        
        self.lr = 1e-2
        self.dynamic = Neural_ODE_MLP(layers,1,1, method)
        self.dynamic.read_data(path)
        #log_path = f"{method}_OCP_data.csv"
        #with open(log_path, "w") as f:
            #f.write("epoch,loss,lr\n")
        for epoch in range(trainin_episodes):
            loss, lr = self.dynamic.train_step(
                learning_rate_init=self.lr, max_iter=15)
    #        f.write(f"{epoch},{loss},{lr}\n")
            self.lr = lr
        self.dynamic_learned = True


    # x' = f(x,u) = x + u + 1, x(0) = 0
    def forward_integration(self,u,x0 = 0.0):
        x = np.zeros(self.N+1)
        x[0] = x0
        if self.dynamic_learned == False:
            for i in range(self.N):
                x[i+1] = x[i] + self.h * (x[i] + u[i] + 1)
        else:
            for i in range(self.N):
                x[i+1] = x[i] + self.h * self.dynamic.compute(
                    x[i],u[i])[0]
        return x
    
    # p' = -H_x  = -L_x - p f_x mit L_x = 1 
    # p' = -(1+p) p(1) =  -> p_k = p_{k+1} - (- h*(1+p_{k+1}))
    def backward_integration(self,x,u):
        p = np.zeros(self.N + 1)
        p[self.N] = 2*x[self.N]  # Endwert
        if self.dynamic_learned == False:
            for i in range(self.N): 
                p[self.N -i -1] = p[self.N - i] + self.h * (1 + p[self.N - i])
        else: 
            for i in range(self.N):
                p[self.N -i -1] = p[self.N - i] + self.h * (
                    1 + p[self.N - i]*self.dynamic.derivative_x(
                        x[self.N-i-1], u[self.N-i-1]
                        )[0,0]
                    )
        return p
    
    # J(u) = h * sum_i=0^´N-1 (x_i + u_i^2) + (x_N)^2
    def compute_cost(self, x, u):
        return self.h* np.sum(x[:self.N] + u**2) + x[self.N]**2
    
    # Gradient -H_u = -L_u - p f_u = -2u - p mit -L_u = -2u
    def compute_gradient(self, x,p):
        gradH = np.zeros_like(self.u)
        if self.dynamic_learned == False:
            gradH = -2 * self.u - p[1:]
        else:
            for i in range(self.N):
                gradH[i] = -2*self.u[i] -p[i]*self.dynamic.derivative_u(
                    x[i], self.u[i])[0,0]
        return gradH
    
    # Bedingung: J(u_new) <= J(u^k) - c * beta^m J'(u^k)^2 
    def armijo_step(self, d,x ,c=1e-2, beta=0.5, iter_max=10):
        for m in range(iter_max):
            u_new = self.u + (beta**m)*d
            J_old = self.compute_cost(x,self.u)
            J_new = self.compute_cost(self.forward_integration(u_new), u_new)
            # Prüfe Armijo Bedingung
            if J_new <= J_old - c*self.h*(beta**m)*np.linalg.norm(d)**2:
                break
        return beta**m

    def gradient_descent(self, max_iter=1000, tol=1e-6):
        self.J_numerical = 0.0
        for _ in range(max_iter):
            x = self.forward_integration(self.u,x0 = 0.0)
            p = self.backward_integration(x,self.u)
            d = self.compute_gradient(x,p)

            # Schrittweite bestimmen
            alpha = self.armijo_step(d,x)
            if np.linalg.norm(self.u + alpha * d - self.u) < tol:
                break
            # Steuerung aktualisieren
            self.u = self.u + alpha * d

        # Wert von x speichern
        self.x = self.forward_integration(self.u)

        # Wert J= self.h * sum_{i=0}^{N-1} x_i * (u_i)^2 + (x_N)^2
        for step in range(self.N):
            self.J_numerical += (-1)*(self.direct_reward(self.x[step], self.u[step]))
        self.J_numerical += (-1)*self.terminal_reward(self.x[self.N])


    # Interaktion mit Environment für den RL Algorithmus
    # R(x_k,u_k) = -h*(x+u^2)
    #----------------------------------------------------------------------------
    def direct_reward(self, x, u, cost = False):
        if cost == False:
            return - (self.h * (x + u**2))
        else:
            return self.h * (x + u**2)

    #  Ableitung des Rewards: L_u und L_x
    # d/du L(x,u) = d/du (x+u^2) = 2u
    def L_u(self,x,u):
        return 2*u

    # d/dx L(x,u) = d/dx (x+u^2) = 1
    def L_x(self,x,u):
        return 1.0

    # Terminal Bedingung p(t_f) = nabla_x Phi(x(t_f)) = 2x(1)
    def terminal_reward(self, x , cost = False):
        if cost==False:
            return - (x**2)
        else:
            return x**2

    def f_x(self, x, u):
        if self.dynamic_learned:
            return self.dynamic.derivative_x(x, u)[0, 0]
        return 1.0

    def f_u(self, x, u):
        if self.dynamic_learned:
            return self.dynamic.derivative_u(x, u)[0, 0]
        return 1.0

    # p(t_f) = nabla_x Phi(x(t_f))
    def transversality_condition(self, xN):
        return 2*xN

    # Euler-Schritt im Fall dass die Dynmaik 
    # gelernt ist verwenden wir das MLP: f vs. MLP
    #--------------------------------------------------------------------------
    def get_next_state(self, x, u):
        if self.dynamic_learned == False:
            return x + self.h * (x + u + 1)
        else:
            return x + self.h * self.dynamic.compute(x,u)[0]

    # OU Noise: dY = -alpha Y dt + sigma*dW
    # Euler-Maruyama: Y_{n+1} = Y_n - alpha Y_n h + sigma sqrt(h) * N(0,1)
    def noise_generation(self, alpha=0.15, sigma=0.2):
        Y_old = 0.0 
        trajectory = np.zeros(self.N)
        for i in range(self.N):
            noise = np.random.normal(0,1)
            Y_new = Y_old - alpha * Y_old + noise * sigma * np.sqrt(self.h)
            Y_old = Y_new
            trajectory[i] = Y_new
        return trajectory
        
    
    # p' = -(1+p), p(1) = 2x(1) -> p(t) = -1 + A exp(-t) -> A = 1 + 2x(1) exp(1)
    # p = (6e^2 -4e/ e^2 + 1) exp(-t) -1
    def p_analytic(self):
        return ((6 * np.exp(2) - 4 * np.exp(1)) / (np.exp(2) + 1)) * np.exp(-self.t) - 1

    # H_u = 0 -> u = -p/2 -> u = (-1/2) (A exp(-t) -1)
    # u = 1/2 - (3e^2 -2e/ e^2 + 1) exp(-t)
    def u_analytic(self):
        return 0.5 - ((3*np.exp(2) - 2*np.exp(1)) / (np.exp(2) + 1)) * np.exp(-self.t)

    # x' = x + u + 1, x(0) = 0 -> x(t) = B exp(t) + A/4 exp(-t) - 3/2
    # x = [(3+2e)exp(t) + (3e^2 -2e)exp(-t)]/2(e^2 +1) - 3/2
    def x_analytic(self):
        return ((3 + 2 * np.exp(1)) * np.exp(self.t) + (3 * np.exp(2) - 2 * np.exp(1)) * np.exp(-self.t)) \
            / (2 * (np.exp(2) + 1)) - 1.5
