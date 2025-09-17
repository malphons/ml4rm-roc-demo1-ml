%% Synthetic ROC vs. Theoretical ROC (equal-variance Gaussian model)
% Empirical ROC is computed directly from data (no formula),
% then we overlay the theoretical ROC derived from the same model.
% Theoretical ROC (equal variances): TPR = 1 - Phi( Phi^{-1}(1 - FPR) - d' )
% with d' = (mu1 - mu0)/sigma and AUC_theory = Phi(d'/sqrt(2))

clear; clc; close all; rng(7);

% -----------------------------
% Model & sample sizes
% -----------------------------
Npos = 5000;       % # of positive samples
Nneg = 5000;       % # of negative samples
sigma = 1.0;       % equal variance for both classes

% Three separations -> three ROC curves (worse, better, near-perfect)
dprimes = [1.0, 2.0, 4.0];  % controls separability

% Colors (close to your earlier plot)
C_blue  = [0 0.4470 0.7410];
C_green = [0.4660 0.6740 0.1880];
C_orng  = [0.9290 0.6940 0.1250];
C_red   = [0.85 0 0];

% Map d' to a color and label
curveSpec = [
    struct('d', dprimes(3), 'color', C_blue,  'name', 'Near-perfect')  % 4.0
    struct('d', dprimes(2), 'color', C_green, 'name', 'Better')        % 2.0
    struct('d', dprimes(1), 'color', C_orng,  'name', 'Worse')         % 1.0
];

% -----------------------------
% Figure scaffold
% -----------------------------
figure('Color','w','Position',[100 100 760 720]);
ax = gca; hold on; box on; grid on; axis([0 1 0 1]); axis square;
xlabel('False positive rate','FontWeight','bold');
ylabel('True positive rate','FontWeight','bold');
title('ROC curve: Empirical (markers) vs. Theoretical (lines)','FontWeight','bold');
ax.GridAlpha = 0.25; ax.LineWidth = 1.2;

% Random classifier baseline
FPR_line = linspace(0,1,300);
plot(FPR_line, FPR_line, '--', 'Color', C_red, 'LineWidth', 2.2);
text(0.14,0.16,'Random classifier', 'Rotation',35, 'Color', C_red, 'FontWeight','bold');

legendItems = gobjects(0);

% -----------------------------
% Helper: Empirical ROC from raw scores & labels
% -----------------------------
empiricalROC = @(scores, labels) localEmpiricalROC(scores, labels); % defined at end of file section

% -----------------------------
% Build curves at three d' values
% -----------------------------
for k = 1:numel(curveSpec)
    d = curveSpec(k).d;
    col = curveSpec(k).color;
    name = curveSpec(k).name;

    % Choose means so that (mu1 - mu0)/sigma = d'
    mu0 = 0;                    % negatives
    mu1 = d * sigma;            % positives

    % --- Synthetic data (scores) ---
    S0 = mu0 + sigma * randn(Nneg,1);   % negative scores
    S1 = mu1 + sigma * randn(Npos,1);   % positive scores
    scores = [S0; S1];
    labels = [zeros(Nneg,1); ones(Npos,1)];  % 0 = negative, 1 = positive

    % --- Empirical ROC (from thresholds over observed scores) ---
    [FPR_emp, TPR_emp] = empiricalROC(scores, labels);

    % --- Theoretical ROC for equal-variance Gaussians ---
    % TPR = 1 - Phi( Phi^{-1}(1 - FPR) - d')
    TPR_the = 1 - normcdf( norminv(1 - FPR_line) - d );

    % --- AUCs ---
    % Empirical AUC via trapezoid (FPR is already monotone)
    AUC_emp = trapz(FPR_emp, TPR_emp);
    % Theoretical AUC is Phi(d'/sqrt(2))
    AUC_the = normcdf(d / sqrt(2));

    % --- Plot ---
    % Theory (smooth line)
    p_the = plot(FPR_line, TPR_the, 'LineWidth', 3, 'Color', col);
    % Empirical (thin markers)
    p_emp = plot(FPR_emp, TPR_emp, '-.', 'MarkerSize', 8, 'Color', 'k');

    legendItems(end+1) = p_the; %#ok<SAGROW>
    legendLabels{k} = sprintf('%s (AUC emp=%.3f, th=%.3f)', name, AUC_emp, AUC_the);
end

% Perfect point
plot(0,1,'o','MarkerSize',9,'MarkerFaceColor',C_blue,'MarkerEdgeColor','none');
text(0.02, 0.98, 'Perfect classifier', 'Color', C_blue, 'FontWeight','bold', 'VerticalAlignment','top');

% Legend
lg = legend([legendItems p_emp], [legendLabels 'empirical'], 'Location','southeast');
lg.Box = 'on';

% ---- local function (placed at end of script or in its own file) ----
function [FPR, TPR] = localEmpiricalROC(scores, labels)
    % labels: 0=negative, 1=positive
    labels = labels(:) > 0;
    scores = scores(:);

    % Sort by score descending (thresholds sweep high->low)
    [scoresSorted, idx] = sort(scores, 'descend');
    labelsSorted = labels(idx);

    P = sum(labelsSorted);     % # positives
    N = sum(~labelsSorted);    % # negatives

    % Cumulative TP/FP as threshold moves downward
    TP_cum = cumsum(labelsSorted);       % count positives seen so far
    FP_cum = cumsum(~labelsSorted);      % count negatives seen so far

    % At each score, classify everything >= that score as positive
    % To avoid duplicates causing vertical steps, evaluate only at unique scores
    [~, firstIdx] = unique(scoresSorted, 'stable');
    TP = TP_cum(firstIdx);
    FP = FP_cum(firstIdx);

    % Convert to rates
    TPR = TP / max(P,1);
    FPR = FP / max(N,1);

    % Include the endpoints (0,0) and (1,1)
    FPR = [0; FPR; 1];
    TPR = [0; TPR; 1];
end
