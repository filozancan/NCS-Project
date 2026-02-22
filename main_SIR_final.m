%% MAIN SIMULATION SCRIPT: SIR EPIDEMIC & OPINION DYNAMICS
% This script executes 3 specific cases to analyze the evolution of the epidemic
% under different media conditions and behavior conversion rates (alpha).
%
% Outputs:
%   Saves .mat files containing SIR history, opinion trends, and metrics.
clear; clc; close all;

% --- GLOBAL SETTINGS ---
nm = 400;           % Number of repetitions (Monte Carlo). Increase to 400 for final results.
num_workers = 16;    % Number of parallel workers
n_agents = 1446;    % Number of agents

% Start Parallel Pool if not already running
poolobj = gcp('nocreate');
if isempty(poolobj)
    parpool('local', num_workers);
end

tic; % Start timer

%% ========================================================================
%  Case 1: Addition of special agents (q)
%  Objective: see how the introduction of special agents affects the opinion dynaics.
% ========================================================================
disp('>>> STARTING Case 1: Addition of special agents...');

g_fixed = 0.15;         % fixed g
alpha_fixed = 0.8;      % Fixed alpha
p_fixed = 0.3;          % fixed p
special_agents = [      % different special agents vectors
    0.0     0.0     0.0     0.0     0.0     0.0     0.0     0.0;
    0.3     0.0     0.0     0.0     0.0     0.0     0.0     0.0;
    0.0     0.3     0.0     0.0     0.0     0.0     0.0     0.0;
    0.0     0.0     0.3     0.0     0.0     0.0     0.0     0.0;
    0.0     0.0     0.0     0.3     0.0     0.0     0.0     0.0;
    0.0     0.0     0.0     0.0     0.3     0.0     0.0     0.0;
    0.0     0.0     0.0     0.0     0.0     0.3     0.0     0.0;   
    0.0     0.0     0.0     0.0     0.0     0.0     0.3     0.0;   
    0.0     0.0     0.0     0.0     0.0     0.0     0.0     0.3;   

];

for k = 1:size(special_agents,1)
    curr_sa = special_agents(k,:);
    % Pre-allocate storage
    SIR_stack = zeros(3, 501, nm); % Store SIR curves for all runs
    op_trends = zeros(501, nm);    % Store opinion evolution
    part_ratios = zeros(1, nm);    % Participation Ratios
    final_agent_ops = zeros(n_agents, nm); % final_agent_opinions
    euc_norms = zeros(1, nm); % Euclidean Norm
    
    parfor i = 1:nm
        [~, trend, x_out, ~, sir_hist] = brocast_media_SIR_final(g_fixed, 0, alpha_fixed, 'Arc', p_fixed, 1, curr_sa);
        
        SIR_stack(:,:,i) = sir_hist;
        op_trends(:,i) = trend;
        
        current_final_ops = x_out(2,:); % save final opinions of agents
        final_agent_ops(:, i) = current_final_ops';
        E = sqrt(sum((current_final_ops - 1).^2)); % compute euclidean norm wrt opinion 1 (what I want to achieve)
        euc_norms(i) = E;
    end
    
    % Save data for this specific q
    filename = sprintf('Results_Case1_sa_%.0f.mat', k);
    save(filename, 'SIR_stack', 'op_trends', 'euc_norms', 'final_agent_ops', 'curr_sa');
    fprintf('   -> Completed sa = %.0f\n', k);
end

%% ========================================================================
%  Case 2: VARYING SINGLE MEDIA OPINION (q)
%  Objective: Fix alpha, vary single media opinion 'q' from -1 to 1.
%  Alpha fixed at 0.8 (default high compliance).
% ========================================================================
disp('>>> STARTING Case 2: Single Media Variable Opinion...');

q_values = -1:0.2:1;      % Range of q (opinion of the media)
alpha_fixed = 0.8;        % Fixed alpha
special_agents = [0.03 0.02 0.06 0.02 0.03 0.04 0.02 0.35];

for k = 1:length(q_values)
    curr_q = q_values(k);
    
    % Pre-allocate storage
    SIR_stack = zeros(3, 501, nm); % Store SIR curves for all runs
    op_trends = zeros(501, nm);    % Store opinion evolution
    part_ratios = zeros(1, nm);    % Participation Ratios
    final_agent_ops = zeros(n_agents, nm); % final_agent_opinions
    
    parfor i = 1:nm
        % Call function: Single media (g=1, dist_type='Single')
        % brocast_media_SIR_v3(g, q, alpha, dist_type, p_param,delay)
        [~, trend, x_out, ~, sir_hist] = brocast_media_SIR_final(0, curr_q, alpha_fixed, 'Single', 0, 1, special_agents);
        
        SIR_stack(:,:,i) = sir_hist;
        op_trends(:,i) = trend;
        
        % Calculate Participation Ratio (P) for final opinion
        % P = (sum(xi^2))^2 / (n * sum(xi^4))
        final_ops = x_out(2,:);
        P = (sum(final_ops.^2))^2 / (n_agents * sum(final_ops.^4));
        part_ratios(i) = P;
        final_agent_ops(:, i) = final_ops';
    end
    
    % Save data for this specific q
    filename = sprintf('Results_Case2_q_%.1f.mat', curr_q);
    save(filename, 'SIR_stack', 'op_trends', 'part_ratios', 'final_agent_ops', 'curr_q', 'alpha_fixed');
    fprintf('   -> Completed q = %.1f\n', curr_q);
end

%% ========================================================================
%  Case 3: VARYING ALPHA WITH STRONG PROPAGANDA
%  Objective: Single media with high q=0.9. Vary alpha from 0 to 1.
% ========================================================================
disp('>>> STARTING Case 3: Varying Alpha with Strong Propaganda...');

alpha_values = 0:0.2:1;   % Range of alpha
q_fixed = 0.9;            % Fixed strong propaganda
special_agents = [0.03 0.02 0.06 0.02 0.03 0.04 0.02 0.35];

for k = 1:length(alpha_values)
    curr_alpha = alpha_values(k);
    
    SIR_stack = zeros(3, 501, nm);
    op_trends = zeros(501, nm);
    final_agent_ops = zeros(n_agents, nm);
    
    parfor i = 1:nm
        % Call function: Single media (g=1), q=0.9
        [~, trend, x_out, ~, sir_hist] = brocast_media_SIR_final(0, q_fixed, curr_alpha, 'Single', 0, 1, special_agents);
        
        SIR_stack(:,:,i) = sir_hist;
        op_trends(:,i) = trend;
        final_agent_ops(:, i) = x_out(2,:)';
    end
    
    filename = sprintf('Results_Case3_alpha_%.1f.mat', curr_alpha);
    save(filename, 'SIR_stack', 'op_trends', 'final_agent_ops', 'curr_alpha', 'q_fixed');
    fprintf('   -> Completed alpha = %.1f\n', curr_alpha);
end

%% ========================================================================
%  Case 4: ARC DISTRIBUTION (MULTIPLE MEDIA)
%  Objective: Find lowest peak using Arc distribution.
%  Varying parameter 'p' (shift) of the Arc distribution to see effect.
%  Alpha fixed at 0.8. Media percentage fixed at 15% (0.15).
% ========================================================================
disp('>>> STARTING Case 4: Arc Distribution Analysis...');

p_values = 0:0.2:1;       % Parameter p for Arc distribution (shifts the average)
g_percent = 0.15;         % 15% of agents are media
alpha_c3 = 0.8;
special_agents = [0.03 0.02 0.06 0.02 0.03 0.04 0.02 0.35];

for k = 1:length(p_values)
    curr_p = p_values(k);
    
    SIR_stack = zeros(3, 501, nm);
    euc_norms = zeros(1, nm); % Euclidean Norm
    op_trends = zeros(501, nm);
    final_agent_ops = zeros(n_agents, nm);
    G_collection = cell(1, nm);
    
    parfor i = 1:nm
        % Call function: Multi media (g=0.15), dist_type='Arc', p_param=curr_p
        [~, trend, x_out, G_out, sir_hist] = brocast_media_SIR_final(g_percent, 0, alpha_c3, 'Arc', curr_p, 1, special_agents);
        
        SIR_stack(:,:,i) = sir_hist;
        op_trends(:,i) = trend;
        
        current_final_ops = x_out(2,:); % save final opinions of agents
        final_agent_ops(:, i) = current_final_ops';
        E = sqrt(sum((current_final_ops - 1).^2)); % compute euclidean norm wrt opinion 1 (what I want to achieve)
        euc_norms(i) = E;
        G_collection{i} = G_out; % save opinions of all the media
    end

    G_sample = G_collection{1}; % only save media for first iteration, all will be the same
    
    filename = sprintf('Results_Case4_Arc_p_%.1f.mat', curr_p);
    save(filename, 'SIR_stack', 'op_trends', 'final_agent_ops', 'euc_norms', 'G_sample', 'curr_p', 'g_percent');
    fprintf('   -> Completed Arc p = %.1f\n', curr_p);
end

%% ========================================================================
%  Case 5: VARYING DELAY IN STARTING EPIDEMIC
%  Objective: patients zero at t = 1, 150 or 300
% ========================================================================
disp('>>> STARTING Case 5: Epidemic Delay Analysis...');

q_fixed = 0;       
p_fixed = 1;              % 90% of media are guided
g_percent = 0.15;           % 15% of agents are media
alpha_fixed = 0.8;
delay_values = [1 100 200 300 400];
special_agents = [0.03 0.02 0.06 0.02 0.03 0.04 0.02 0.35];
dist_tp = 'Guided';

for k = 1:length(delay_values)
    curr_del = delay_values(k);
    
    SIR_stack = zeros(3, 501, nm);
    op_trends = zeros(501, nm);
    final_agent_ops = zeros(n_agents, nm);
    
    parfor i = 1:nm
        % Call function: Multi media (g=0.15), dist_type='Arc', p_param=curr_p
        [~, trend, x_out, ~, sir_hist] = brocast_media_SIR_final(g_percent, q_fixed, alpha_fixed, dist_tp, p_fixed, curr_del, special_agents);
        SIR_stack(:,:,i) = sir_hist;
        op_trends(:,i) = trend;
        
        current_final_ops = x_out(2,:); % save final opinions of agents
        final_agent_ops(:, i) = current_final_ops';
    end
    
    filename = sprintf('Results_Case5_Delay_%.0f.mat', curr_del);
    save(filename, 'SIR_stack', 'op_trends', 'final_agent_ops');
    fprintf('   -> Completed Delay t = %.0f\n', curr_del);
end
total_time = toc;
disp(['ALL SIMULATIONS COMPLETED IN ' num2str(total_time/60) ' MINUTES.']);