function dataset_generate1(NumSamples)
    B = 5;              % cố định B = 3 block
    
    % 1. KHỞI TẠO SẴN KÍCH THƯỚC MẢNG (Tránh lỗi phình bộ nhớ)
    dataset = zeros(NumSamples, 5 + B); 
    
    % 2. TÍNH TOÁN TRƯỚC HỆ SỐ QUADRATURE (Loại bỏ Symbolic Math khỏi vòng lặp)
    order = 20;
    Q_cache = cell(4, 1); 
    t = sym('t');
    L_n = laguerreL(order, t);
    x_base = double(roots(sym2poly(L_n)));
    w_base = double(x_base ./ ((order+1)^2 * (laguerreL(order+1, x_base)).^2));
    
    fprintf('Đang tiền tính toán nghiệm Laguerre cho Quadrature...\n');
    for U_val = 2:4 % U = 1 dùng Integral nên không cần tính Quadrature
        L_n_alpha = laguerreL(order, U_val-2, t);
        xtil = double(roots(sym2poly(L_n_alpha)));
        wtil = double(real(exp(gammaln(order+U_val-1) + log(xtil) - gammaln(order+1) - ...
            2*log(order+1) - 2*log(laguerreL(order+1, U_val-2, xtil)))));
        Q_cache{U_val} = struct('x', x_base, 'w', w_base, 'xtil', xtil, 'wtil', wtil);
    end
    fprintf('Hoàn tất tiền tính toán!\nBắt đầu chạy mô phỏng...\n');

    % 3. CHẠY SONG SONG BẰNG PARFOR
    parfor s = 1:NumSamples
        % Random tham số hệ thống
        mu    = rand();
        rho   = mu^2;
        U     = randi([1, 4]);
        gamma_val = rand()*12; % Tránh dùng tên hàm gamma của MATLAB
        N     = randi([80, 120]);
        
        allL = GenerateAllL(N, B);
        
        bestP = inf; % Dùng inf thay vì 1 để an toàn hơn
        bestL = zeros(1,B);
        
        % Lấy dữ liệu Quadrature đã tính trước (nếu U > 1)
        q_data = [];
        if U > 1
            q_data = Q_cache{U};
        end

        for i = 1:size(allL,1)
            L = allL(i,:);
            % Truyền thêm q_data vào hàm CalcOutage
            pout = CalcOutage(gamma_val, L, rho, U, 'Quadrature', order, q_data);
            if pout < bestP
                bestP = pout;
                bestL = L;
            end
        end
        
        % Lưu thành 1 dòng vào mảng tĩnh
        dataset(s, :) = [rho, mu, U, gamma_val, N, bestL];
        fprintf("Sample %d/%d DONE\n", s, NumSamples);
    end
    
    save('dataset.mat', 'dataset');
    disp("Dataset tạo xong!");
end

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% BẢN SỬA ĐỔI CỦA CalcOutage
% Nhận thêm biến q_data để không phải chạy sym('t') bên trong
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
function [pout] = CalcOutage(gamma_v, L, rho, U, method, order, q_data)
    %--------------- Single user case ------------------------------------
    if (U == 1 || nargin < 4)
        pout = ones(1,length(gamma_v));
        for kb = 1:length(L)
            fun = @(rb) 0.5*exp(-rb/2).*...
                (1-marcumq(sqrt(rho*rb./(1-rho)),sqrt(gamma_v./(1-rho)),1)).^L(kb);
            pout = pout.*integral(fun, 0, inf, 'ArrayValued',true);
        end
        
    %--------------- Multi user case -------------------------------------
    else
        %---------------- Direct integration method ----------------------
        if strcmp(method, 'Integral')
            pout = ones(1,length(gamma_v));
            for kg = 1:length(pout)
                for kmu = 1:length(L)
                    fint = @(r_b, rtil_b) rtil_b.^(U-2).*exp(-(r_b+rtil_b)/2)...
                             .*Gfun(r_b, rtil_b, gamma_v(kg), U, rho).^L(kmu);
                    pout(kg) = pout(kg) * ...
                            (integral2(fint, 0, inf, 0, inf))/(2^U*gamma(U-1));
                end
            end
            
        %---------------- Quadrature approximation -----------------------
        elseif strcmp(method, 'Quadrature')
            % DÙNG CACHE CHUẨN BỊ SẴN, BỎ TOÀN BỘ LOGIC SYMBOLIC
            x = q_data.x;
            w = q_data.w;
            xtil = q_data.xtil;
            wtil = q_data.wtil;
            
            % Store each summand in a 3D tensor
            Gmatrix = zeros(order, order, length(gamma_v));
            for ki = 1:order
                for kj = 1:order
                    Gmatrix(ki,kj,:) = Gfun(2*x(kj), 2*xtil(ki), gamma_v, U, rho);
                end
            end
    
            % Computes outage probability
            pout = ones(length(gamma_v),1);
            for kmu = 1:length(L)
                pout = pout.* squeeze(sum(wtil.*(Gmatrix.^L(kmu)).*w.',[1 2]))/gamma(U-1);
            end
           
        else
            error('Integration method must be indicated')
        end
    end

    %---------------------------------------------------------------------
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
end