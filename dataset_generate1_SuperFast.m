function dataset_generate1_SuperFast(NumSamples)
    B = 5;              % Nâng lên 5 block
    dataset = zeros(NumSamples, 5 + B); 
    
    order = 20;
    Q_cache = cell(4, 1); 
    t = sym('t');
    L_n = laguerreL(order, t);
    x_base = double(roots(sym2poly(L_n)));
    w_base = double(x_base ./ ((order+1)^2 * (laguerreL(order+1, x_base)).^2));
    
    fprintf('Đang tiền tính toán nghiệm Laguerre cho Quadrature...\n');
    for U_val = 2:4 
        L_n_alpha = laguerreL(order, U_val-2, t);
        xtil = double(roots(sym2poly(L_n_alpha)));
        wtil = double(real(exp(gammaln(order+U_val-1) + log(xtil) - gammaln(order+1) - ...
            2*log(order+1) - 2*log(laguerreL(order+1, U_val-2, xtil)))));
        Q_cache{U_val} = struct('x', x_base, 'w', w_base, 'xtil', xtil, 'wtil', wtil);
    end
    fprintf('Hoàn tất tiền tính toán!\nBắt đầu chạy mô phỏng siêu tốc...\n');

    parfor s = 1:NumSamples
        mu    = rand();
        rho   = mu^2;
        U     = randi([1, 4]);
        gamma_val = rand()*12; 
        N     = randi([80, 120]);
        
        % Sinh toàn bộ L (Với B=5 có thể lên tới vài triệu dòng)
        allL = GenerateAllL(N, B);
        
        q_data = [];
        if U > 1
            q_data = Q_cache{U};
        end
        
        % 1. TẠO BẢNG TRA CỨU (Chỉ tính đúng N lần, thay vì hàng triệu lần)
        V_array = PrecomputeV_array(gamma_val, rho, U, N, order, q_data);
        
        % 2. VECTOR HÓA TOÀN PHẦN (Phép màu của MATLAB)
        % allL đang chứa các số nguyên từ 1 đến N. 
        % Lệnh dưới đây sẽ thay thế từng số nguyên bằng giá trị OP tương ứng trong V_array
        P_matrix = V_array(allL); 
        
        % Tính tích theo từng hàng (tương đương với việc nhân các block L_i với nhau)
        P_all = prod(P_matrix, 2); 
        
        % 3. TÌM TỔ HỢP TỐI ƯU NHANH NHẤT
        [~, best_idx] = min(P_all);
        bestL = allL(best_idx, :);
        
        % Lưu dữ liệu
        dataset(s, :) = [rho, mu, U, gamma_val, N, bestL];
        fprintf("Sample %d/%d DONE (N=%d, %d combinations)\n", s, NumSamples, N, size(allL,1));
    end
    
    save('dataset.mat', 'dataset');
    disp("Dataset tạo xong!");
end

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% HÀM MỚI: Chỉ tính OP một lần duy nhất cho các kích thước block từ 1 đến N
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
function V_array = PrecomputeV_array(gamma_val, rho, U, N, order, q_data)
    V_array = zeros(1, N);
    
    if U == 1
        for n = 1:N
            fun = @(rb) 0.5*exp(-rb/2).*...
                (1-marcumq(sqrt(rho*rb./(1-rho)),sqrt(gamma_val./(1-rho)),1)).^n;
            V_array(n) = integral(fun, 0, inf, 'ArrayValued',true);
        end
    else
        % Chuẩn bị ma trận Gmatrix MỘT LẦN cho mọi độ dài n
        x = q_data.x; w = q_data.w;
        xtil = q_data.xtil; wtil = q_data.wtil;
        
        Gmatrix = zeros(order, order);
        for ki = 1:order
            for kj = 1:order
                Gmatrix(ki,kj) = Gfun(2*x(kj), 2*xtil(ki), gamma_val, U, rho);
            end
        end
        
        % Tính OP cho từng độ dài n
        for n = 1:N
            V_array(n) = sum(wtil .* (Gmatrix.^n) .* w.', 'all') / gamma(U-1);
        end
    end
end

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% Hàm phụ trợ (được gọi bên trong PrecomputeV_array)
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
function [G] = Gfun(r_b, rtil_b, gam, U, rho)
    summatory = 0;
    for k = 0:(U-2)
        for j = 0:(U-k-2)
            summatory = summatory + exp(gammaln(U-k-1) - gammaln(U-j-k-1)...
                - gammaln(j+1) + ((j+k)/2)*log(r_b./rtil_b)) .* (gam+1).^k ...
                .* gam.^((j-k)/2) .* ...
                besseli(j+k, rho*sqrt(gam.*r_b.*rtil_b)/(1-rho)./(gam+1),1)...
                .* exp((rho/(1-rho)./(gam+1)).*...
                    (sqrt(gam.*r_b.*rtil_b)-(gam.*rtil_b+r_b)/2));
        end
    end
    G = marcumq(sqrt(rho*gam.*rtil_b/(1-rho)./(gam+1)), ...
                   sqrt(rho*r_b/(1-rho)./(gam+1)),U-1) - ...
           (1./(gam+1)).^(U-1).*summatory;
    G(isnan(G)) = 0; 
end