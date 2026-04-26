function Compare_Methods()
    % -------------------------------------------------------------------
    % 1. KHỞI TẠO CÁC THÔNG SỐ NGẪU NHIÊN CHUNG (1 MẪU DUY NHẤT)
    % -------------------------------------------------------------------
    rng('shuffle'); % Thay đổi seed ngẫu nhiên mỗi lần chạy
    
    mu2   = 0.95 + rand() * 0.049;  % Hệ số tương quan trong khối (0.95 - 0.999)
    U     = randi([1, 4]);          % Số lượng người dùng
    gamma = rand() * 5 + 1;         % Ngưỡng SIR (tùy chỉnh khoảng cho dễ nhìn)
    N     = randi([8, 12]);         % Số lượng cổng anten
    W     = rand() * 2 + 1;         % Khẩu độ anten (1 - 3 bước sóng)
    Nsamples = 1e4;                 % Số mẫu Monte-Carlo cho SimOutage (nên để 1e4 - 1e5)

    fprintf('================ THÔNG SỐ ĐẦU VÀO ================\n');
    fprintf('N = %d, W = %.2f, U = %d, gamma = %.2f, mu2 = %.4f\n', N, W, U, gamma, mu2);
    
    % Tạo ma trận Jakes thực tế và tính trị riêng để tìm số khối B
    ports_pos = linspace(0, W, N); 
    dist_matrix = abs(ports_pos - ports_pos'); 
    Sigma_Jakes = besselj(0, 2 * pi * dist_matrix); 
    rho_vec = sort(real(eig(Sigma_Jakes)), 'descend');
    
    B = sum(rho_vec > 1); % Số khối
    if B == 0, B = 1; end
    fprintf('Số khối mục tiêu (B) = %d\n', B);
    fprintf('==================================================\n\n');

    % -------------------------------------------------------------------
    % 2. TÍNH TOÁN VECTOR L THEO 3 PHƯƠNG PHÁP
    % -------------------------------------------------------------------
    
    % --- Phương pháp 1: Thuật toán 1 (BlockCorrelation) ---
    L_alg1 = BlockCorrelation(N, rho_vec, B, mu2);
    L_alg1 = L_alg1(:)'; % Chuyển thành vector hàng
    
    % --- Phương pháp 2: Ground Truth (Tìm L quét cạn bằng CalcOutage) ---
    % Lưu ý: Ta dùng CalcOutage để tìm L_GT vì nó tính bằng công thức tích phân rất nhanh.
    % Nếu dùng SimOutage trong vòng lặp quét cạn này sẽ tốn nhiều ngày để chạy.
    allL = GenerateAllL(N, B); 
    best_pout_calc = inf;
    L_GT = zeros(1, B);
    for i = 1:size(allL, 1)
        pout_temp = CalcOutage(gamma, allL(i,:), mu2, U, 'Quadrature', 20);
        if pout_temp < best_pout_calc
            best_pout_calc = pout_temp;
            L_GT = allL(i,:);
        end
    end
    
    % --- Phương pháp 3: Machine Learning ---
    % GỌI HÀM DỰ ĐOÁN TỪ ML CỦA BẠN. 
    % Ở đây tôi dùng một hàm giả lập (Placeholder), bạn sẽ thay bằng model thực tế.
    L_ML = Predict_L_MachineLearning(mu2, U, gamma, N, W, B); 
    
    fprintf('Vector L (Algorithm 1): %s\n', mat2str(L_alg1));
    fprintf('Vector L (Machine Lrn): %s\n', mat2str(L_ML));
    fprintf('Vector L (Ground Trut): %s\n\n', mat2str(L_GT));

    % -------------------------------------------------------------------
    % 3. CHUYỂN ĐỔI VECTOR L THÀNH MA TRẬN KHỐI (BLOCK-DIAGONAL MATRIX)
    % -------------------------------------------------------------------
    Sigma_alg1 = BuildBlockMatrix(L_alg1, mu2, N);
    Sigma_ML   = BuildBlockMatrix(L_ML, mu2, N);
    Sigma_GT   = BuildBlockMatrix(L_GT, mu2, N);

    % -------------------------------------------------------------------
    % 4. CHẠY MÔ PHỎNG MONTE-CARLO BẰNG HÀM SimOutage
    % -------------------------------------------------------------------
    fprintf('Đang chạy SimOutage (Monte-Carlo) với %d mẫu...\n', Nsamples);
    
    % 1. Thực tế tham chiếu (Dùng ma trận Jakes gốc)
    pout_Jakes_Real = SimOutage(Nsamples, gamma, Sigma_Jakes, U);
    
    % 2. Đánh giá Thuật toán 1
    pout_alg1 = SimOutage(Nsamples, gamma, Sigma_alg1, U);
    
    % 3. Đánh giá Machine Learning
    pout_ML = SimOutage(Nsamples, gamma, Sigma_ML, U);
    
    % 4. Đánh giá Ground Truth L
    pout_GT = SimOutage(Nsamples, gamma, Sigma_GT, U);

    % -------------------------------------------------------------------
    % 5. TỔNG KẾT KẾT QUẢ
    % -------------------------------------------------------------------
    fprintf('================ KẾT QUẢ OUTAGE PROBABILITY ================\n');
    fprintf('Thực tế (Jakes gốc) : %.4f (Đây là bia ngắm chuẩn nhất)\n', pout_Jakes_Real);
    fprintf('Ground Truth L      : %.4f (Mức tối ưu cực hạn của xấp xỉ khối)\n', pout_GT);
    fprintf('Algorithm 1         : %.4f\n', pout_alg1);
    fprintf('Machine Learning    : %.4f\n', pout_ML);
    fprintf('============================================================\n');
    
    if pout_ML <= pout_alg1
        fprintf('=> THÀNH CÔNG: Machine Learning có hiệu năng bằng hoặc TỐT HƠN Thuật toán 1!\n');
    else
        fprintf('=> THẤT BẠI: Thuật toán 1 vẫn đang tốt hơn ML. Cần train lại ML.\n');
    end
end

% =======================================================================
% HÀM PHỤ: DỰNG MA TRẬN KHỐI TỪ VECTOR L
% Chuyển [L1, L2, L3] thành ma trận Sigma khối đường chéo NxN
% =======================================================================
function Sigma = BuildBlockMatrix(L, mu2, N)
    Sigma = zeros(N, N);
    current_idx = 1;
    for i = 1:length(L)
        sz = L(i);
        if sz > 0
            % Tạo 1 khối có tương quan mu2
            block = ones(sz, sz) * mu2;
            % Đường chéo chính của khối phải bằng 1 (tương quan của anten với chính nó)
            block(1:sz+1:end) = 1; 
            
            % Lắp khối vào ma trận lớn
            Sigma(current_idx:current_idx+sz-1, current_idx:current_idx+sz-1) = block;
            current_idx = current_idx + sz;
        end
    end
end

% =======================================================================
% HÀM PHỤ: MÔ PHỎNG GỌI MACHINE LEARNING (BẠN SẼ THAY THẾ HÀM NÀY BẰNG MODEL CỦA BẠN)
% =======================================================================
function L_ML = Predict_L_MachineLearning(mu2, U, gamma, N, W, B)
    % NẾU BẠN TRAIN BẰNG MATLAB (Regression Learner):
    % load('my_trained_ml_model.mat', 'trainedModel');
    % inputs = [mu2, U, gamma, N, W, B];
    % L_raw = trainedModel.predict(inputs);
    % L_ML = PostProcess_L(L_raw, N, B); % Viết thêm hàm làm tròn sao cho tổng = N
    
    % --- Dưới đây chỉ là logic placeholder để script chạy được ---
    % Giả sử ML dự đoán ra một vector hơi khác GT một chút
    allL = GenerateAllL(N, B);
    random_guess_idx = randi([1, size(allL, 1)]);
    L_ML = allL(random_guess_idx, :); 
end