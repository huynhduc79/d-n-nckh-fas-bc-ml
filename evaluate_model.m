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
    % Sửa lại abs(sinc) để đồng nhất với công thức trong file dataset_generate
    mu2 = abs(sinc(2 * d)); 
    
    fprintf("\n--- ĐÁNH GIÁ: W=%.2f, N=%d, d=%.3f, mu2=%.3f ---\n", W, N, d, mu2);
    
    % 1. ML prediction
    input = [W U gamma N];
    L_ML_raw = predict(net, input);
    L_ML = floor(L_ML_raw);
    L_ML(L_ML < 1) = 1;
    diffN = N - sum(L_ML);
    if diffN > 0
        % Tính phần dư thập phân
        remainder = mod(L_ML_raw, 1); 
        % Sắp xếp các khối có phần dư từ cao xuống thấp
        [~, sorted_idx] = sort(remainder, 'descend');
        % Phân phối
        for j = 1:diffN
            target_idx = sorted_idx(mod(j-1, length(L_ML)) + 1);
            L_ML(target_idx) = L_ML(target_idx) + 1;
        end
    end
    % Đảm bảo L_ML là vector hàng để truyền vào CalcOutage chuẩn xác
    L_ML = reshape(L_ML, 1, []); 
    disp("L từ ML: "); disp(L_ML);
    
    % 2. BlockCorrelation baseline
    Num_eig = length(L_ML);   
    Sigma = toeplitz(sinc(2 * d * (0:N-1))); % Ma trận hiệp phương sai
    Sigma_jakes = toeplitz(besselj(0, 2*pi*(0:N-1)*W/(N-1)));
    lambda_true = sort(eig(Sigma), 'descend');
    
    L_BC = BlockCorrelation(N, lambda_true, Num_eig, mu2);
    diffN_BC = N - sum(L_BC);
    if diffN_BC ~= 0
        L_BC(1) = L_BC(1) + diffN_BC;
    end
    % Đảm bảo L_BC là vector hàng
    L_BC = reshape(L_BC, 1, []);
    disp("L từ BlockCorrelation: "); disp(L_BC);
    
    % 3. Tìm L tối ưu (Tận dụng sức mạnh GPU + Vector hóa)
    allL = GenerateAllL(N, length(L_ML));
    
    % Thay thế vòng lặp for chậm chạp bằng 1 lệnh gọi GPU duy nhất
    pout_all = CalcOutage1(gamma, allL, mu2, U, 'Quadrature', 20);
    
    % Lấy trực tiếp P_OPT và L_opt từ mảng kết quả
    [P_OPT, idx_min] = min(pout_all);
    L_opt = allL(idx_min, :);
    
    disp("L tối ưu (brute-force): "); disp(L_opt);
    
    % 4. Tính Outage Probability (Gộp tính toán)
    % Gộp L_ML và L_BC thành 1 ma trận 2 hàng để tính 1 lần duy nhất
    L_eval = [L_ML; L_BC];
    P_eval = CalcOutage1(gamma, L_eval, mu2, U, 'Quadrature', 20);
    
    P_ML = P_eval(1);
    P_BC = P_eval(2);
    
    % 5. MÔ PHỎNG THỰC TẾ (Monte-Carlo với SimOutage)
    % Cài đặt số vòng lặp Monte Carlo. 1e5 là mức khá ổn, nếu có thời gian có thể tăng lên 1e6
    Nsamples = 1e5; 
    fprintf("\nĐang chạy mô phỏng Monte-Carlo với %d mẫu...\n", Nsamples);
    P_SIM = SimOutage(Nsamples, gamma, Sigma_jakes, U);
    
    % 6. In ra toàn bộ kết quả so sánh
    fprintf("\n--- KẾT QUẢ OUTAGE PROBABILITY ---\n");
    fprintf("Outage_SIM  = %.4e (Ground Truth từ mô phỏng)\n", P_SIM);
    fprintf("Outage_OPT  = %.4e (Lý thuyết tối ưu)\n", P_OPT);
    fprintf("Outage_ML   = %.4e (Dự đoán ML)\n", P_ML);
    fprintf("Outage_BC   = %.4e (Baseline BC)\n", P_BC);
    
end