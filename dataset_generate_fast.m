function dataset_generate_fast(NumSamples)
    % 1. Xử lý RAM (Chỉ gọi 4 luồng để bảo vệ 5GB RAM còn trống)
    poolobj = gcp('nocreate');
    if isempty(poolobj)
        parpool('local', 4); 
    elseif poolobj.NumWorkers > 6
        delete(poolobj);
        parpool('local', 4);
    end

    % 2. Cấp phát mảng dạng Cell Array 
    dataset_cell = cell(NumSamples, 5);   
    
    % Hỗ trợ thanh tiến trình không nghẽn I/O
    D = parallel.pool.DataQueue;
    afterEach(D, @(~) fprintf('.')); 
    fprintf('Đang tạo %d samples bằng Random Sampling...\n', NumSamples);

    % 3. Chạy đa luồng song song
    parfor s = 1:NumSamples
        % Random tham số hệ thống
        W     = 5;     
        U     = randi([1,3]);
        gamma_dB = -5 + 15 * rand(); 
        gamma = 10^(gamma_dB / 10);  
        N     = randi([25, 150]);          
        
        d = W / (N - 1);
        mu2 = abs(sinc(2 * d)); 
        
        Sigma_jakes = toeplitz(besselj(0, 2*pi*(0:N-1)*W/(N-1)));
        rho = sort(eig(Sigma_jakes),'descend');
        Num_eig = sum(rho > N/100);
        
        % --- THAY THẾ GenerateAllL BẰNG RANDOM SAMPLING ---
        % Tạo ngẫu nhiên 10,000 cấu hình thay vì vét cạn hàng tỷ trường hợp
        K_samples = 10000; 
        allL = zeros(K_samples, Num_eig);
        
        for k = 1:K_samples
            % Thuật toán "Stars and Bars" để chia ngẫu nhiên N thành Num_eig phần > 0
            dividers = sort(randperm(N - 1, Num_eig - 1));
            allL(k, :) = diff([0, dividers, N]);
        end
        % Lọc bỏ các cấu hình bị trùng lặp sinh ra do tính ngẫu nhiên
        allL = unique(allL, 'rows'); 
        % ----------------------------------------------------
        
        % Tính Outage Ground-truth (Mô phỏng Monte Carlo qua GPU)
        bestP = SimOutage1(2e5, gamma, Sigma_jakes, U);
        
        % 4. TỐI ƯU CỰC MẠNH: Tính toán Outage giải tích toàn bộ ma trận allL CÙNG MỘT LÚC
        pout_all = CalcOutage1(gamma, allL, mu2, U, 'Quadrature', 20);
        
        % Tìm ra cấu hình L có giá trị pout gần với bestP của Jakes nhất
        [~, idx_min] = min(abs(pout_all - bestP));
        bestL = allL(idx_min, :);
        
        % 5. Lưu nguyên 1 hàng vào Cell Array an toàn
        dataset_cell(s, :) = {W, U, gamma, N, bestL};
        
        send(D, s);
    end
    
    fprintf('\n');
    % Lưu thẳng tập dữ liệu dạng cell array
    dataset = dataset_cell;
    save('dataset.mat', 'dataset');
    disp('Dataset tạo xong!');
end