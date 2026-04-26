function dataset_generate(NumSamples)
    dataset = [];   
    for s = 1:NumSamples
        % Random tham số hệ thống
        W     = 5;     % Chiều dài 
        U     = randi([1,3]);
        gamma_dB = -5 + 15 * rand(); 
        gamma = 10^(gamma_dB / 10);  
        N     = randi([25, 150]);          
        
        % d: Khoảng cách giữa các cổng
        % mu2: Hệ số tương quan tương đương (sinc^2 hoặc sinc tùy mô hình)
        d = W / (N - 1);
        mu2 = abs(sinc(2 * d)); 

        Sigma_jakes = toeplitz(besselj(0, 2*pi*(0:N-1)*W/(N-1)));
        rho = sort(eig(Sigma_jakes),'descend');
        Num_eig = sum(rho > N/100);

        allL = GenerateAllL(N, Num_eig);

        bestP = SimOutage(2e5,gamma,Sigma_jakes,U);
        
        denta_P=1;
        
        bestL = zeros(1,Num_eig);
        
        for i = 1:size(allL,1)
            L = allL(i,:);
            % Tính toán Outage tối ưu dựa trên mu2
            pout = CalcOutage(gamma, L, mu2, U, 'Quadrature', 20);
            if abs(pout - bestP) < denta_P
                denta_P = abs(pout - bestP);
                bestL = L;
            end
        end
        
        dataset = [dataset; W U gamma N bestL]; 
        fprintf("Sample %d/%d DONE\n", s, NumSamples);
    end
    save dataset.mat dataset
    disp("Dataset tạo xong!");
end