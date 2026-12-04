%% Glacier Sensor: Gillespie Simulation and Exact Comparison
clear; clc; close all;
rng(42); % For reproducibility

% 1. Model Parameters (States: 1=A, 2=S, 3=L, 4=D, 5=R)
Q_full = [
    -4,  2,  1,  1,  0;   % A
     2, -3,  1,  0,  0;   % S
     0,  1, -4,  1,  2;   % L
     0,  0,  0,  0,  0;   % D (absorbing)
     0,  0,  0,  0,  0    % R (absorbing)
];

Q_C = Q_full(1:3, 1:3);
r_vec = sum(Q_full(1:3, 4:5), 2); % Total exit rate from each working state: [4; 0; 3]
e_A = [1; 0; 0];

% Exact analytical quantities from (a) and (b)
exact_mean = 25 / 26;
exact_sd   = sqrt(605 / 676);
exact_lost = 8 / 13;

% 2. Gillespie Simulation
N_runs = 1e4;
exit_times = zeros(N_runs, 1);
absorbed_state = zeros(N_runs, 1); % 4 = Lost (D), 5 = Retrieved (R)

for k = 1:N_runs
    state = 1; % Start in A
    t = 0;
    while state <= 3
        rates = Q_full(state, :);
        rates(state) = 0;          % Outgoing rates only
        total_rate = sum(rates);
        
        % Exponential holding time
        dt = -log(rand()) / total_rate;
        t = t + dt;
        
        % Choose next state proportional to rates
        cum_probs = cumsum(rates) / total_rate;
        state = find(rand() <= cum_probs, 1, 'first');
    end
    exit_times(k) = t;
    absorbed_state(k) = state;
end

% 3. Summary Comparison Table
sim_mean = mean(exit_times);
sim_sd   = std(exit_times);
sim_lost = mean(absorbed_state == 4);

fprintf('--- Comparison (N = %d runs from state A) ---\n', N_runs);
fprintf('%-22s | %-12s | %-12s\n', 'Metric', 'Exact', 'Simulated');
fprintf('----------------------------------------------------\n');
fprintf('%-22s | %-12.4f | %-12.4f\n', 'Mean Exit Time (days)', exact_mean, sim_mean);
fprintf('%-22s | %-12.4f | %-12.4f\n', 'Std Dev (days)', exact_sd, sim_sd);
fprintf('%-22s | %-12.4f | %-12.4f\n', 'Fraction Lost (D)', exact_lost, sim_lost);

% 4. Plot 1: Histogram of Exit Times vs Exact Phase-Type Density f(t)
t_grid = linspace(0, max(exit_times), 400);
f_exact = zeros(size(t_grid));
for idx = 1:length(t_grid)
    f_exact(idx) = e_A' * expm(t_grid(idx) * Q_C) * r_vec;
end

figure('Name', 'Exit Time Density', 'Position', [100, 100, 700, 450]);
histogram(exit_times, 50, 'Normalization', 'pdf', ...
    'FaceColor', [0.3, 0.6, 0.85], 'EdgeColor', 'w', 'DisplayName', 'Gillespie Simulation');
hold on;
plot(t_grid, f_exact, 'r-', 'LineWidth', 2, ...
    'DisplayName', 'Exact Density f(t) = e_A^T e^{tQ_C} r');
xlabel('Exit Time \tau (days)');
ylabel('Probability Density');
title('Exit Time Distribution from State A');
legend('Location', 'northeast');
grid on;

% 5. Plot 2: Tail Probability P(tau > t) on Log Scale vs Slowest Decay e^{\mu_1 t}
evals = eig(Q_C);
mu_1 = max(evals); % Largest eigenvalue (closest to 0, since all are negative)
fprintf('\nEigenvalues of Q_C: %.4f, %.4f, %.4f (slowest decay mu_1 = %.4f)\n', ...
    evals(1), evals(2), evals(3), mu_1);

t_tail = linspace(0, 6, 300);
surv_exact = zeros(size(t_tail));
surv_emp   = zeros(size(t_tail));
ones_vec   = ones(3, 1);

for idx = 1:length(t_tail)
    surv_exact(idx) = e_A' * expm(t_tail(idx) * Q_C) * ones_vec;
    surv_emp(idx)   = mean(exit_times > t_tail(idx));
end
slowest_decay = exp(mu_1 * t_tail);

figure('Name', 'Survival Tail on Log Scale', 'Position', [150, 150, 700, 450]);
semilogy(t_tail, surv_emp, 'b-', 'LineWidth', 1.8, 'DisplayName', 'Empirical P(\tau > t)');
hold on;
semilogy(t_tail, surv_exact, 'k--', 'LineWidth', 1.8, 'DisplayName', 'Exact P(\tau > t) = e_A^T e^{tQ_C} 1');
semilogy(t_tail, slowest_decay, 'r:', 'LineWidth', 2, ...
    'DisplayName', sprintf('Slowest Decay e^{\\mu_1 t} (\\mu_1 = %.3f)', mu_1));
xlabel('Time t (days)');
ylabel('Survival Probability P(\tau > t) (log scale)');
title('Tail Decay of Exit Time vs Dominant Eigenvalue Mode');
legend('Location', 'southwest');
grid on;