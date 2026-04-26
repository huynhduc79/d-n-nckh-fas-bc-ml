function [pout] = CalcOutage1(gamma_v, L, rho, U, method, order)
    % L CÓ THỂ LÀ VECTOR HOẶC MA TRẬN TẤT CẢ CÁC CẤU HÌNH CÙNG LÚC.
    
    %--------------- Single user case -> Evaluation of Eq. (43) ----------
    if (U == 1 || nargin < 4)
        max_L = max(L(:));
        S_array = zeros(max_L, length(gamma_v));
        
        % Tính trước giá trị tích phân cho từng block size (chỉ tính 1 lần)
        for l_val = 1:max_L
            fun = @(rb) 0.5*exp(-rb/2).*...
                (1-marcumq(sqrt(rho*rb./(1-rho)),sqrt(gamma_v./(1-rho)),1)).^l_val;
            for kg = 1:length(gamma_v)
                 S_array(l_val, kg) = integral(@(rb) fun(rb), 0, inf, 'ArrayValued', true);
            end
        end
        
        % Map dữ liệu nhanh chóng thay vì chạy vòng lặp
        if length(gamma_v) == 1
            pout = prod(S_array(L), 2);
        else
            pout = zeros(size(L,1), length(gamma_v));
            for kg = 1:length(gamma_v)
                pout(:, kg) = prod(S_array(L, kg), 2);
            end
        end
        
    %--------------- Multi user case -------------------------------------
    else
        if strcmp(method, 'Integral')
            % (Giữ nguyên logic cũ nếu dùng Integral)
            pout = ones(1,length(gamma_v));
            for kg = 1:length(pout)
                for kmu = 1:length(L)
                    fint = @(r_b, rtil_b) rtil_b.^(U-2).*exp(-(r_b+rtil_b)/2)...
                             .*Gfun(r_b, rtil_b, gamma_v(kg), U, rho).^L(kmu);
                    pout(kg) = pout(kg) * (integral2(fint, 0, inf, 0, inf))/(2^U*gamma(U-1));
                end
            end
            
        %---------------- Quadrature approximation (Eq. (31)) -------------
        elseif strcmp(method, 'Quadrature')
            % 1. Tính toán nghiệm Symbolic trên CPU (CHỈ TÍNH 1 LẦN)
            t = sym('t');
            L_n = laguerreL(order, t);
            x = roots(sym2poly(L_n));
            w = x./((order+1)^2 * (laguerreL(order+1, x)).^2);
    
            L_n_alpha = laguerreL(order, U-2, t);
            xtil = roots(sym2poly(L_n_alpha));
            wtil = real(exp(gammaln(order+U-1) +log(xtil) - gammaln(order+1) - ...
                2*log(order+1) - 2*log(laguerreL(order+1, U-2, xtil))));
            
            % 2. Tính Gmatrix trên CPU (để tránh lỗi tương thích marcumq trên GPU)
            Gmatrix = zeros(order, order, length(gamma_v));
            for ki = 1:order
                for kj = 1:order
                    Gmatrix(ki,kj,:) = Gfun(2*x(kj), 2*xtil(ki), gamma_v, U, rho);
                end
            end
    
            % === BẮT ĐẦU CHUYỂN DỮ LIỆU SANG GPU (RTX 3050 Ti) ===
            Gmatrix_gpu = gpuArray(double(Gmatrix));
            w_gpu       = gpuArray(double(w.'));
            wtil_gpu    = gpuArray(double(wtil));
            
            max_L = max(L(:));
            % Cấp phát bộ nhớ trên GPU cho các phép tính mảng
            S_array_gpu = zeros(max_L, length(gamma_v), 'gpuArray');
            
            % Tính trước S(l) cho TẤT CẢ các độ dài block L có thể có
            for l_val = 1:max_L
                temp = sum(wtil_gpu .* (Gmatrix_gpu.^l_val) .* w_gpu, [1 2]);
                S_array_gpu(l_val, :) = squeeze(temp) / gamma(U-1);
            end
            
            % 3. Map kết quả siêu tốc (Không cần dùng vòng lặp for)
            if length(gamma_v) == 1
                % Lấy trực tiếp index từ ma trận L
                pout_gpu = prod(S_array_gpu(L), 2);
            else
                pout_gpu = zeros(size(L, 1), length(gamma_v), 'gpuArray');
                for kg = 1:length(gamma_v)
                    S_slice = S_array_gpu(:, kg);
                    pout_gpu(:, kg) = prod(S_slice(L), 2);
                end
            end
           
            % Kéo kết quả từ VRAM của card hình về lại RAM máy tính
            pout = gather(pout_gpu);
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