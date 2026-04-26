function evaluate_model()
    load trained_net.mat net
    load dataset.mat dataset
    
    i = randi(length(dataset));
    W     = dataset(i,1); 
    U     = dataset(i,2);
    gamma = dataset(i,3);
    N     = dataset(i,4);
    
    % Tính toán d và mu2 từ W và N
    d = W / (N - 1);
    mu2 = sinc(2 * d); 
    
    fprintf("\n--- ĐÁNH GIÁ: W=%.2f, N=%d d=%.3f, mu2=%.3f ---\n", W, N, d, mu2);

    % 1. ML prediction
    input = [W U gamma N];
    L_ML_raw = predict(net, input);
    L_ML = floor(L_ML_raw);
    L_ML(L_ML < 1) = 1;
    diffN = N - sum(L_ML);
    if diffN > 0
    % Tính phần dư thập phân (ví dụ 4.7 có phần dư là 0.7)
    remainder = mod(L_ML_raw, 1); 
    
    % Sắp xếp các khối có phần dư từ cao xuống thấp
    [~, sorted_idx] = sort(remainder, 'descend');
    
    % Phân phối từng cổng còn thiếu vào các khối đứng đầu danh sách này
    for j = 1:diffN
        target_idx = sorted_idx(mod(j-1, length(L_ML)) + 1);
        L_ML(target_idx) = L_ML(target_idx) + 1;
    end
end
    disp("L từ ML: "); disp(L_ML);

    % 2. BlockCorrelation baseline
    Num_eig = length(L_ML);   
    Sigma = toeplitz(sinc(2 * d * (0:N-1))); % Tạo ma trận Clarke từ d
    lambda_true = sort(eig(Sigma), 'descend');
    
    L_BC = BlockCorrelation(N, lambda_true, Num_eig, mu2);
    diffN_BC = N - sum(L_BC);
    if diffN_BC ~= 0
        L_BC(1) = L_BC(1) + diffN_BC;
    end
    disp("L từ BlockCorrelation: "); disp(L_BC.');

    % 3. Tìm L tối ưu (Brute-force)
    allL = GenerateAllL(N, length(L_ML));
    bestP = 1;
    L_opt = allL(1,:);
    for k = 1:size(allL,1)
        L = allL(k,:);
        pout = CalcOutage(gamma, L, mu2, U, 'Quadrature', 20);
        if pout < bestP
            bestP = pout;
            L_opt = L;
        end
    end
    disp("L tối ưu (brute-force): "); disp(L_opt);

    % 4. Tính Outage Probability
    P_ML  = CalcOutage(gamma, L_ML,  mu2, U, 'Quadrature', 20);
    P_BC  = CalcOutage(gamma, L_BC,  mu2, U, 'Quadrature', 20);
    P_OPT = CalcOutage(gamma, L_opt, mu2, U, 'Quadrature', 20);
    
    fprintf("\nOutage_ML   = %.4e\n", P_ML);
    fprintf("Outage_BC   = %.4e\n", P_BC);
    fprintf("Outage_OPT  = %.4e\n", P_OPT);
end