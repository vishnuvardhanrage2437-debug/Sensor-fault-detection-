

clear; clc; close all;

%% 1. Settings you can change
m          = 8;        % number of sensors
n          = 3;        % number of true quantities
T          = 200;      % number of time samples
noiseLevel = 0.05;     % noise size (readings are off by at most this much)
tauDetect  = 0.5;      % flag a sample when ||e|| > tauDetect
tolStop    = 0.25;     % stop the sparse search when what is left is below this
tauFault   = 0.5;      % call a sensor faulty when its estimated fault is bigger than this
maxFaults  = 2;        % most faulty sensors allowed in one sample
outDir     = 'graphs'; % PNG files are saved here
if ~exist(outDir,'dir'), mkdir(outDir); end

%% 2. Build the data
H = [ 1.0   0.5   0.2;      % each row says how one sensor sees the 3 quantities
      1.0  -0.3   0.6;
      0.8   1.0  -0.4;
      0.5   0.9   0.7;
      1.0   0.2  -0.8;
      0.6  -0.7   0.9;
      0.9   0.4   0.3;
      0.4  -0.9  -0.5];

t = 1:T;
X = [2.0*sin(2*pi*t/100);            % true quantities over time
     1.5*cos(2*pi*t/40);
     1.0 + 0.5*sin(2*pi*t/70)];

F_true = zeros(m, T);                % injected faults
F_true(3, [30 85 150]) = [ 4.0 -3.5  4.5];    % sensor 3: spikes
F_true(6, 60:69)       =   2.5;               % sensor 6: bias for 10 samples
F_true(8, [110 175])   = [-4.0  3.5];         % sensor 8: spikes
F_true(2, 140:147)     =  -2.5;               % sensor 2: bias for 8 samples
F_true(5, 100:105)     =   1.2;               % sensor 5: small bias for 6 samples
F_true([1 7], 120)     = [ 3.0 -3.5];         % sensors 1 and 7 fail together

r0 = sin((1:m)'*12.9898 + (1:T)*78.233) * 43758.5453;
E0 = 2*(r0 - floor(r0)) - 1;                  % fixed "noise" pattern between -1 and 1

Y = H*X + F_true + noiseLevel*E0;             % what the sensors report

%% 3. Least squares and projection
P = H * ((H'*H) \ H');               % projects onto the column space of H
Q = eye(m) - P;                      % projects onto what H cannot explain
E = Q * Y;                           % unexplained part (one column per time sample)
eNorm = sqrt(sum(E.^2, 1));          % ||e|| at each time sample

%% 4. Find the faults (sparse recovery, Orthogonal Matching Pursuit)
%  Column j of Q is the "signature" a fault in sensor j leaves in e.
Qlen = sqrt(sum(Q.^2, 1))';                    % length of each signature
detected = eNorm > tauDetect;
F_est = zeros(m, T);
for k = find(detected)
    r = E(:,k);  res = r;  support = [];       % sensors chosen so far
    for it = 1:maxFaults
        score = abs(Q' * res) ./ Qlen;         % how well each signature matches what is left
        score(support) = 0;
        [~, j] = max(score);                   % best matching sensor
        support = [support j];                 %#ok<AGROW>
        coef = Q(:,support) \ r;               % least squares: size of each fault
        res  = r - Q(:,support) * coef;        % what is still unexplained
        if norm(res) < tolStop, break; end
    end
    F_est(support,k) = coef;
end

%% 5. Score the result and correct the data
isFault = abs(F_true) > 0;
isFlag  = abs(F_est)  > tauFault;

TP = nnz( isFault &  isFlag);
FP = nnz(~isFault &  isFlag);
FN = nnz( isFault & ~isFlag);
precision = TP / (TP + FP);
recall    = TP / (TP + FN);
F1        = 2*precision*recall / (precision + recall);

X_raw = H \ Y;                       % least squares with the faults left in
X_fix = H \ (Y - F_est);             % least squares after removing the faults
errRaw = norm(X_raw - X, 'fro') / sqrt(numel(X));
errFix = norm(X_fix - X, 'fro') / sqrt(numel(X));

fprintf('Sensors x samples        : %d x %d  (%d true quantities)\n', m, T, n);
fprintf('Samples flagged          : %d of %d\n', nnz(detected), T);
fprintf('Largest healthy ||e||    : %.3f\n', max(eNorm(~detected)));
fprintf('Smallest flagged ||e||   : %.3f\n', min(eNorm(detected)));
fprintf('True fault entries       : %d\n', nnz(isFault));
fprintf('Flagged entries          : %d\n', nnz(isFlag));
fprintf('TP = %d, FP = %d, FN = %d\n', TP, FP, FN);
fprintf('Precision = %.3f, Recall = %.3f, F1 = %.3f\n', precision, recall, F1);
fprintf('RMS error of x, raw      : %.3f\n', errRaw);
fprintf('RMS error of x, corrected: %.3f\n', errFix);

%% 6. Graphs 1 to 7: the results
figure('Name','Sensor readings');                                   % Graph 1
imagesc(Y); colorbar;
title('Sensor readings Y'); xlabel('Time'); ylabel('Sensor');
saveas(gcf, fullfile(outDir,'Graph1_sensor_readings.png'));

figure('Name','Size of e');                                         % Graph 2
plot(t, eNorm, 'b'); hold on;
plot([1 T], [tauDetect tauDetect], 'r--', 'LineWidth', 1.2); grid on;
title('Size of the unexplained part ||e||'); xlabel('Time'); ylabel('||e||');
legend('||e||', 'Threshold');
saveas(gcf, fullfile(outDir,'Graph2_size_of_e.png'));

figure('Name','True faults');                                       % Graph 3
imagesc(F_true); colorbar; caxis([-5 5]);
title('True faults'); xlabel('Time'); ylabel('Sensor');
saveas(gcf, fullfile(outDir,'Graph3_true_faults.png'));

figure('Name','Estimated faults');                                  % Graph 4
imagesc(F_est); colorbar; caxis([-5 5]);
title('Estimated faults'); xlabel('Time'); ylabel('Sensor');
saveas(gcf, fullfile(outDir,'Graph4_estimated_faults.png'));

figure('Name','Fault map');                                         % Graph 5
[ri, ci] = find(isFault);  [rf, cf] = find(isFlag);
plot(ci, ri, 'ro', 'MarkerSize', 7); hold on;
plot(cf, rf, 'b.', 'MarkerSize', 10);
axis([0 T+1 0.5 m+0.5]); set(gca, 'YDir', 'reverse'); grid on;
legend('True fault', 'Flagged', 'Location', 'southoutside', 'Orientation', 'horizontal');
title('Fault map'); xlabel('Time'); ylabel('Sensor');
saveas(gcf, fullfile(outDir,'Graph5_fault_map.png'));

figure('Name','Sensor 3'); k = 3;                                   % Graph 6
plot(t, Y(k,:), 'Color', [0.6 0.6 0.6]); hold on;
plot(t, H(k,:)*X_fix, 'b', 'LineWidth', 1.5);
plot(t(isFlag(k,:)), Y(k, isFlag(k,:)), 'ro', 'MarkerFaceColor', 'r');
legend('Reading', 'Expected from x (corrected)', 'Flagged fault', 'Location', 'southoutside', 'Orientation', 'horizontal');
title(sprintf('Sensor %d', k)); xlabel('Time'); ylabel('Reading'); grid on;
saveas(gcf, fullfile(outDir,'Graph6_sensor3.png'));

%% 7. Graph 7: how does noise change the result?
levels = [0.05 0.1 0.2 0.4 0.8 1.2];
F1s    = zeros(size(levels));
for i = 1:numel(levels)
    Yi = H*X + F_true + levels(i)*E0;
    Ei = Q * Yi;
    Fi = zeros(m, T);
    for k = find(sqrt(sum(Ei.^2, 1)) > tauDetect)
        r = Ei(:,k);  res = r;  support = [];
        for it = 1:maxFaults
            score = abs(Q' * res) ./ Qlen;
            score(support) = 0;
            [~, j] = max(score);
            support = [support j];                 %#ok<AGROW>
            coef = Q(:,support) \ r;
            res  = r - Q(:,support) * coef;
            if norm(res) < tolStop, break; end
        end
        Fi(support,k) = coef;
    end
    f  = abs(Fi) > tauFault;
    tp = nnz(isFault & f);  fp = nnz(~isFault & f);  fn = nnz(isFault & ~f);
    F1s(i) = 2*tp / (2*tp + fp + fn);
end
figure('Name','Effect of noise');
plot(levels, F1s, '-o', 'LineWidth', 1.5); grid on; ylim([0 1.05]);
xlabel('Noise level'); ylabel('F1 score');
title('Detection quality versus noise');
saveas(gcf, fullfile(outDir,'Graph7_noise_vs_F1.png'));

%% 8. Graph 8: bar graph of the faults injected per sensor
biasCnt = zeros(1,m);  spikeCnt = zeros(1,m);
for j = 1:m
    nz = double(isFault(j,:));
    d  = diff([0 nz 0]);
    len = find(d==-1) - find(d==1);                % length of each run of faulty samples
    biasCnt(j)  = sum(len(len > 1));               % several samples in a row: bias
    spikeCnt(j) = sum(len == 1);                   % one sample: spike
end
figure('Name','Faults per sensor');
bar([biasCnt' spikeCnt']);
set(gca,'XTickLabel',arrayfun(@(i) sprintf('Sensor %d',i),1:m,'UniformOutput',false));
try, xtickangle(30); catch, end
ylabel('Faulty samples'); title('Faults injected per sensor'); legend('Bias','Spike','Location','northeast');
saveas(gcf, fullfile(outDir,'Graph8_faults_per_sensor.png'));

%% 9. Graphs 9 and 10: covariance and correlation of the sensor readings
C  = cov(Y');                                      % m x m, how much two sensors vary together
Rm = C ./ sqrt(diag(C) * diag(C)');                % correlation, from -1 to 1
nn = 128;
cmap = [linspace(0.10,1,nn)' linspace(0.40,1,nn)' linspace(0.66,1,nn)'; ...
        linspace(1,0.78,nn)' linspace(1,0.16,nn)' linspace(1,0.24,nn)'];   % blue - white - red
mats  = {C, Rm};
names = {'Sensor reading covariance','Sensor reading correlation'};
files = {'Graph9_covariance.png','Graph10_correlation.png'};
for g = 1:2
    A = mats{g};  vmax = max(abs(A(:)));
    figure('Name',names{g});
    imagesc(A); colormap(cmap); caxis([-vmax vmax]); colorbar; axis image;
    set(gca,'XTick',1:m,'YTick',1:m);
    for i = 1:m
        for j = 1:m
            if abs(A(i,j)) > 0.6*vmax, tc = 'w'; else, tc = 'k'; end
            text(j,i,sprintf('%.2f',A(i,j)),'HorizontalAlignment','center','Color',tc,'FontSize',8);
        end
    end
    title(names{g}); xlabel('Sensor'); ylabel('Sensor');
    saveas(gcf, fullfile(outDir,files{g}));
end

fprintf('\nSaved 10 figures in the folder "%s".\n', outDir);