function [ave_op, op_trend, x, G, SIR_history] = brocast_media_SIR_final(g,q, alpha_in, dist_type, p_param, delay, sp_agents)
%BROCAST_MEDIA_SIR
% Inputs:
%   g:  ratio number of media/number of agents
%   q: Media opinion (-1 to 1)
%   alpha_in: Behavior conversion rate from opinion (0 to 1, higher means more obedient/responsive)
%   dist_tipe: select the desired distribution patterns of media, can be
%       'Single', 'Uniform', 'Normal', 'Arc'
%   p_param: parameter p for some distributions
%   delay: indicates at what time the epidemic starts
%   sp_agents: choose the quantity of each special agent, in order each
%   element is:
%       Zealot
%       Contrarians
%       Experts
%       Inflexibles
%       Loyal
%       Curious
%       Prejudicial
%       Initially neutral

if nargin < 7
    g = 0.15;
    q = 0.8;
    alpha_in = 0.8;
    dist_type = 'Guided';
    p_param = 1;
    delay = 1;
    %sp_agents = [0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0];
    sp_agents = [0.03 0.02 0.06 0.02 0.03 0.04 0.02 0.35];
end


% --- 1. Parameter Initialization ---
Im = 1;                     % Im: number of interactions with media
Ia = 3;                     % Ia: number of interactions with other agents
beta_base = 0.15;           % How much the virus is contagious by default
gamma = 0.05;               % Healing rate
%alpha                      % Parameter tha sets coupling between opinion 
%                             and behaviour
if alpha_in < 0.000001
    alpha = 0.000001;       % avoid 0 division in round(2/alpha)
else 
    alpha = alpha_in;
end

% --- 2. Load and Build Two-Layer Network ---
load('socfb.mat','ia');     % Importa data from dataset     
A = convert(ia);            % Matrix A: social network from Facebook
n = size(A,1);              % total number of agents

% Build Layer B: Physical Contact Layer (Sparse)
% Some agents are in contact also physically (randomly chosen), it means 
% that the virus can propagate between this agents
physical_ratio = 0.3;      
mask = rand(size(A)) < physical_ratio; 
B = A .* mask;              
B = triu(B, 1);             
B = B + B';                 
B(B > 0) = 1;

% determine number of media
if g < 1 && g > 0                           % if g is percentage of total number of agents
    ng = round(n * g);                      % ng: number of media 
    if mod(ng, 2) == 0; ng = ng + 1; end    % Force odd number
else
    ng = 1;                                 % otherwise only 1 media
end

% --- 3. Opinion Model Initialization ---
x = 1:n;                                % ID of an agent                    
x(2,:) = 2*rand(1,n)-1;                 % Generate random initial opinion, values between [-1, 1]     
x(3,:) = 2*rand(1,n);                   % convergence threshold epsilon_i, values between [0,2]      
for i=1:n
    x(4,i) = rand(1)*(2-x(3,i))+x(3,i); % Repulsion threshold tau_i, values between [0,2], must be larger than convergence threshold
end
x(5,:) = (x(3,:) + x(4,:))/2;           % Horizon eta_i (taking the median between the two thresholds)
x(6,:) = sum(A);                        % Node weights

% Special agents definition: some special agents will be defined:
%   Zaelots: have extreme ideas, don't get influenced and have higher
%       influence on other agents
%   Contrarians: if an opinion is in their convergence threshold, repulsion
%       occur
%   Experts: Have initial opinion between 0.8 and 1, have higher influence
%       on others
%   Inflexibles: they don't change opinion
%   Loyal: they always get influenced by the same media (if it is in their
%       horizon)
%   Curious: have wider horizon
%   Prejudical: if the media or agent opinion have the same sign of their
%       opinion, the convergence threshold will be higher, if the sign is
%       opposite lower convergence threshold and lower repulsion threshold
%   Initially neutral: their initial opinion is 0

x(7,:) = 0;                             % type of agent
x(8,:) = 0;                             % favorite media for loyalist

n_zealot = fix(n*sp_agents(1));         % Zealots                 
n_contrarians = fix(n*sp_agents(2));    % Contrarians
n_experts = fix(n*sp_agents(3));        % Experts
n_inf = fix(n*sp_agents(4));            % Inflexibles
n_loy = fix(n*sp_agents(5));            % Loyal
n_cur = fix(n*sp_agents(6));            % Curious
n_pre = fix(n*sp_agents(7));            % Prejudical
n_init_neutral = fix(n*sp_agents(8));   % Initially neutral
tot_special_agents = n_zealot + n_contrarians + n_experts + n_inf + n_loy + n_cur + n_pre + n_init_neutral;

% Randomly assign the special agents
special_index = randperm(n, tot_special_agents);
curr = 1;
idx_z = special_index(curr : curr+n_zealot-1); curr = curr + n_zealot;
idx_c = special_index(curr : curr+n_contrarians-1); curr = curr + n_contrarians;
idx_e = special_index(curr : curr+n_experts-1); curr = curr + n_experts;
idx_i = special_index(curr : curr+n_inf-1); curr = curr + n_inf;
idx_l = special_index(curr : curr+n_loy-1); curr = curr + n_loy;
idx_cur = special_index(curr : curr+n_cur-1); curr = curr + n_cur;
idx_pre = special_index(curr : curr+n_pre-1); curr = curr + n_pre;
idx_n = special_index(curr : curr+n_init_neutral-1); %curr = curr + n_init_neutral

% Assign a number to each category, so the agent can be recognized
x(7, idx_z) = 1;    % Zealot
x(7, idx_c) = 2;    % Contrarians
x(7, idx_e) = 3;    % Experts
x(7, idx_i) = 4;    % Inflexibles
x(7, idx_l) = 5;    % Loyal
x(7, idx_cur) = 6;  % Curious
x(7, idx_pre) = 7;  % Prejudicial
x(7, idx_n) = 8;    % Initially neutral

% Agents parameters configuration
% zealot 
x(2, idx_z) = sign(rand(1, n_zealot) - 0.5);    % extreme opinion assigment (-1 or +1)
x(6, idx_z) = 300;                              % higher influence
% experts
x(2,idx_e) = 0.8 + 0.2 * rand(1,n_experts);     % opinion set in a range of 0.8 to 1.0
x(6,idx_e) = 300;                               % higher influence
% loyal
x(8,idx_l) = randi(ng,1,n_loy);                 % media ID assigment (from 1 to ng)
% curious 
x(5, idx_cur) = normrnd(1.5, 0.3);              % change the horizon of the agents
% initially neutral
x(2,idx_n) = 0;                                 % initial opinion is neutral = 0

% Definition of media
G = zeros(2, ng); % initialize G
G(1,:) = 1:ng; % set IDs name

% Media distribution pattern gets selected
switch dist_type
    case 'Single'
        % Single Media with fixed opinion q
        G = [1; q];
        
    case 'Uniform'
        % Evenly distributed between -1 and 1
        G(2,:) = 1+(1-G(1,:))/((ng-1)/2);
        
    case 'Normal'
        % Normal distribution N(0, 0.3^2)
        G(2,:)=normrnd(0,0.3,[1,ng]);
        G(2,:)=(G(2,:)>1).*1+(G(2,:)<=1&G(2,:)>=-1).*G(2,:)+(G(2,:)<-1).*-1; %saturation to avoid values greater than 1 or lower than -1
        
    case 'Arc'
        % arc distribution
        G(2,:) = max(min(sqrt(4 - (2/ng * G(1,:)).^2) - p_param, 1), -1); % saturation included
    
    case 'Guided'
        % guided media
        if p_param >= 1                                 % avoid division by 0
            mm = 0;
        else
            mm = fix(ng*(1-p_param)/2)*2+1;             % number of not-guided media, must be odd number
            G(2,1:mm) = 1+(1-G(1,1:mm))/((mm-1)/2);     % uniform distribution
        end
    otherwise
        % Default fallback
        G = [1; 0];
end

% create an opinion matrix that saves opinions at every timestep, can be
% useful for debugging
op = zeros(501, n);     % initialize opinion matrix        
op(1,:) = x(2,:);       % Save initial opinion

% save average opinion of media for debugging
%media_trend = zeros(1, 501);
%media_trend(1) = mean(G(2,:));  

% pre-compute all connected agents
AdjList_A = cell(n, 1);
AdjList_B = cell(n, 1);
for k = 1:n
    AdjList_A{k} = find(A(k, :) == 1);
    AdjList_B{k} = find(B(k, :) == 1);
end

% --- 4. SIR Epidemic Model Initialization ---
Status = zeros(1, n);           % initialize status vector
SIR_history = zeros(3, 501);    % matrix containing 3 vectors of total S-I-R agents
SIR_history(:, 1) = [n; 0; 0];  % All subsceptible at time 1, general case if delay > 1
t = zeros(1, 501);              % initialize time vector

% --- 5. Time Step Loop --- Loop containing opinion dynamics and SIR 
for i=1:500    % Simulate 500 time step, at each step there are some interactions
    if strcmp(dist_type, 'Guided')
        G(2,mm+1:end) = 5.0.^(i/500-1).*2-1;
    end
    %media_trend(i+1) = mean(G(2,:)); 
	t(i+1)=i;
    if i==delay                                         % when delay time reached the epidepic starts, with 1% of agents that are infected
        num_init = round(n * 0.01);                     % 1% of agents is contagious
        patient_zeros = randperm(n, num_init);          % choose some random agents
        Status(patient_zeros) = 1;                      % set their status to infectious
        SIR_history(:,i) = [n-num_init; num_init; 0];   % update new infections
    end
    
    % === Part 1: Opinion Propagation (Network A) ===
    for yy=1:Im  % choose how many interactions each agent have with the media
        % Step 1: Select media to read
        mec(1,:)=op(i,:)+x(5,:)./2; % Upper and lower bounds for individual media selection using horizon,
        mec(2,:)=op(i,:)-x(5,:)./2; % the agent will choose media from this interval
        
        for j=1:n % update opinion from media influence for each agent

            if x(7,j) == 1 || x(7,j) == 4 % check if zealot or inflexibles, don't update the opinion
                continue
            end

            mno=find((G(2,:)<mec(1,j))&(G(2,:)>mec(2,j)));	% IDs list of media that agent j can interact with
            if isempty(mno)	                                % If no media available with similar opinion
                med=x(2,j);	                                % opinion unchanged
            else
                if x(7,j) == 5 && ismember(x(8,j),mno)      % Loyalist check, favourite media must be in their horizon
                    med = G(2, x(8,j));                     % choose favorite media
                else                                        % if it's a normal agent or the favorite media is not in range for a loyalist
                    med=G(2,mno(randperm(length(mno),1)));  % Choose a random media from the list of available media in their horizon
                end
            end

            % UPDATE THE OPINION FROM MEDIA

            % Temporal values used for prejudices
            eps_temp = x(3,j);
            tau_temp = x(4,j);
            if x(7,j) == 7                                      % Check if prejudicial agent
                if sign(x(2,j)) == sign(med)                    % if the media has the same opinion sign we've a higher assimilation
                    eps_temp = eps_temp * 1.5;                  % assimilation is 50% higher
                else
                    % If the media has opposite sign, lower convergence
                    % threshold and reduced repulsion threshold 
                    eps_temp = eps_temp * 0.5;                  % 50% lower
                    tau_temp = max(eps_temp, tau_temp * 0.8);   % 20% lower
                end
            end

            if x(7,j) == 2                                      % contrarians check
                if abs(x(2,j)-med) <= x(3,j)                    % only convergence threshold check
                    x(2,j) = x(2,j)-(med-x(2,j))*0.5;           % they should be attracted, instead they get repulsed
                end
            else                                                % All other agents
                if abs(x(2,j)-med)<= eps_temp                   % ATTRACTION
                    x(2,j)=x(2,j)+0.5*(med-x(2,j)); 
                elseif abs(x(2,j)-med)> tau_temp                % REPULSION
                    x(2,j)=x(2,j)-(med-x(2,j))*(1-abs(x(2,j)))/2;
                end
            end
            x(2,j) = max(-1, min(1, x(2,j)));                   % saturation, be sure opinion is in [-1, 1]
        end
    end
	
    
	for y=1:Ia	                                    % Communicate with Ia number of agents 
		for k=1:n                                   % Opinion exchange for all agents, it will be done Ia times
			fre = AdjList_A{k};	                    % List of friend IDs of node k
			fop=fre(randperm(length(fre),1));	    % Randomly select one friend ID
% 			for s=1:length(fop)	                    % If more than one friend is selected use this

                % Update the opinion of agent k after having an interaction with agent fop

                if x(7,k) == 1 || x(7,k) == 4       % Check if zealot or inflexibles
                    continue                        % No opinion update
                end 
                %temporary thresholds for prejudical
                eps_temp = x(3,k);
                tau_temp = x(4,k);
                % Prejudicial agents logic
                if x(7,k) == 7 
                    if sign(x(2,k)) == sign(x(2,fop))               % if the agent has the same opinion sign we've a higher convergence threshold
                        eps_temp = eps_temp * 1.5;                  % assimilation 50% higher
                    else
                        % If the agent's opinion has opposite sign, less assimilation
                        % threshold and reduce repulsion threshold 
                        eps_temp = eps_temp * 0.5;                  % 50% lower
                        tau_temp = max(eps_temp, tau_temp * 0.8);   % 20% lower
                    end
                end
                if x(7,k) == 2                                      % contrarians check
                    if abs(x(2,k)-x(2,fop)) <= eps_temp             % contrarians don't get repulsed
                        x(2,k)=x(2,k) - (0.5*tanh(x(6,fop)/(100*(x(2,k)-x(2,fop))^2+eps)))*(x(2,fop)-x(2,k)); % should be attracted, but get repulsed
                    end
                else    % opinion update for all other agents
                    if abs(x(2,k)-x(2,fop))<= eps_temp              % Attraction
                        % x(2,k)=x(2,k)+(0.5*log(x(6,k)*x(6,fop))/log(M))*(x(2,fop)-x(2,k));                    %different possible definition of influence coefficient 
                        x(2,k)=x(2,k)+(0.5*tanh(x(6,fop)/(100*(x(2,k)-x(2,fop))^2+eps)))*(x(2,fop)-x(2,k));
                    elseif abs(x(2,k)-x(2,fop(1)))> tau_temp        % Repulsion
                        % x(2,k)=x(2,k)-(log(x(6,k)*x(6,fop))/log(M))*(x(2,fop)-x(2,k))*(1-abs(x(2,k)))/2;      %different possible definition of influence coefficient 
                        x(2,k)=x(2,k)-(tanh(x(6,fop)/(100*(x(2,k)-x(2,fop))^2+eps)))*(x(2,fop)-x(2,k))*(1-abs(x(2,k)))/2;
                    end
                end
                x(2,k) = max(-1, min(1, x(2,k)));                   % saturation
% 			end   % use if more than 1 friend is selected
		end
	end
    
    % === Part 2: Virus Propagation (Network B) ===
    Status_next = Status; 
    for k = 1:n                                                     % do for every agent
        if Status(k) == 0                                           % If agent is susceptible
            protection_level = (x(2,k) + 1) / 2;                    % opinion nomalized between 0 and 1
            % my_beta express how much the virus is contagious for agent k,
            % it depends on base infective rate, alpha and the opinion of
            % agent
            my_beta = beta_base * (1 - alpha * protection_level); 

            neighbors_physical = AdjList_B{k};                 % fing index of agents that can interact physically with k
            num_neighbors = length(neighbors_physical);             % potential number of agents that will be contacted physically
            limit = num_neighbors;                                  % Default: all physical neighbors
            if x(2,k) >= 0.5    
                limit = round(2/alpha);                             % if agent follows rules will go in contact with up to 2/alpha friends
            elseif x(2,k) >= 0
                limit = round(5/alpha);                             % moderate, can go in contact with up to 5/alpha friends
            elseif x(2,k) >= -0.5
                limit = round(10/alpha);                            % max 10/alpha friends
            end
            num_contacts = min(num_neighbors, limit);               % min number of contacts between limit from opinion and default number
            if num_neighbors > 0                                    % if there are some physical neighbors, count how many of them are infected
                neighbors_physical = neighbors_physical(randperm(num_neighbors, num_contacts));
                num_infected_neighbors = sum(Status(neighbors_physical) == 1); %total number of infected neighbors
            else
                num_infected_neighbors = 0;
            end
            
            if num_infected_neighbors > 0                       % if there are infected neighbors 
                prob_infection = 1 - (1 - my_beta)^num_infected_neighbors; % probability of infection, depends on beta and how many infected neighbors
                if rand < prob_infection                        % agent k can be infected with a certain probability
                    Status_next(k) = 1;                         % switch status to Infected 
                end
            end
            
        elseif Status(k) == 1                           % If agent k is infected can recover
            if rand < gamma                             % gamma is recovery rate
                Status_next(k) = 2;                     % switch to Recovered
            end
        end
    end
    Status = Status_next; 
    
    % Save the number of SIR agents over time
    SIR_history(1, i+1) = sum(Status == 0);
    SIR_history(2, i+1) = sum(Status == 1);
    SIR_history(3, i+1) = sum(Status == 2);
    
	op(i+1,:) = x(2,:); %  updated opinion matrix
end

ave_op = mean(x(2,:));      % average opinion of each agent over time
op_trend = mean(op, 2);     % average total opinion over time

%figure(1)
%plot(1:501, op_trend)
