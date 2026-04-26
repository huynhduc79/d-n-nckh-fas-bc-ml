function dataset_generate_optimized(NumSamples, MachineID)
    % ---------------------------------------------------------
    % BƯỚC QUAN TRỌNG NHẤT: KHỞI TẠO RANDOM SEED THEO MÁY
    % ---------------------------------------------------------
    % Dùng thuật toán 'twister' với seed dựa trên MachineID.
    % Điều này đảm bảo Máy 1, Máy 2, Máy 3 có không gian ngẫu nhiên hoàn toàn khác nhau.
    rng(MachineID, 'twister'); 
    
    % Hoặc nếu bạn muốn chắc chắn hơn nữa, có thể dùng thời gian thực:
    % rng('shuffle'); 
    % (Tuy nhiên dùng MachineID sẽ dễ kiểm soát và tái tạo lại kết quả hơn)
    poolobj = gcp('nocreate');
    if isempty(poolobj)
        parpool('local', 8); 
    elseif poolobj.NumWorkers > 10
        delete(poolobj);
        parpool('local', 8);
    end

    % 2. Pre-allocation (Khởi tạo bộ nhớ trước)
    % B = 12 cố định, nên mỗi sample sẽ trả về 16 cột (W, U, gamma, N, và 12 giá trị bestL)
    dataset = zeros(NumSamples, 16);   
    
    % Thiết lập DataQueue để theo dõi tiến độ trong parfor mà không làm nghẽn I/O
    D = parallel.pool.DataQueue;
    afterEach(D, @(~) fprintf('.')); 
    fprintf('Đang tiến hành tạo %d samples bằng Random Sampling...\n', NumSamples);

    % 3. Thay for bằng parfor để chạy đa luồng
    parfor s = 1:NumSamples
        % Random tham số hệ thống
        W     = 5;     
        U     = randi([1,3]);
        gamma_dB = -5 + 10 * rand(); 
        gamma = 10^(gamma_dB / 10);  
        N     = randi([25, 150]);
        B     = 12;              
        
        d = W / (N - 1);
        mu_val = besselj(0, 2*pi*d); % Tính J0(2*pi*d)
        mu2 = mu_val^2; 
        
        % ====================================================================
        % THAY THẾ GenerateAllL BẰNG RANDOM SAMPLING (Tránh bùng nổ tổ hợp)
        % ====================================================================
        K_samples = 10000; % Giới hạn tìm kiếm trong 10,000 cấu hình ngẫu nhiên
        allL = zeros(K_samples, B);
        
        for k = 1:K_samples
            % Thuật toán "Stars and Bars" để chia ngẫu nhiên N thành B phần > 0
            dividers = sort(randperm(N - 1, B - 1));
            allL(k, :) = diff([0, dividers, N]);
        end
        % Lọc bỏ các cấu hình bị trùng lặp do tính ngẫu nhiên
        allL = unique(allL, 'rows'); 
        % ====================================================================
        
        % Tính toán Outage cho toàn bộ các tập con L CÙNG MỘT LÚC trên GPU
        pout_all = CalcOutage1(gamma, allL, mu2, U, 'Quadrature', 20);
        
        % Tìm Outage nhỏ nhất và lấy ra tập L tương ứng
        [bestP, idx_min] = min(pout_all);
        bestL = allL(idx_min, :);
        
        % Ghi trực tiếp vào index của mảng đã cấp phát
        dataset(s, :) = [W, U, gamma, N, bestL]; 
        
        % Báo hiệu hoàn thành 1 vòng lặp (in ra dấu chấm)
        send(D, s);
    end
    
    filename = sprintf('dataset_part%d.mat', MachineID);
    save(filename, 'dataset');
    fprintf('Dataset của Máy %d đã tạo xong và lưu vào %s!\n', MachineID, filename);
end