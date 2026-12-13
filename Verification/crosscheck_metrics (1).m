clear; clc;
K = 5;          % KL grades 0..4
B = 2000;       % bootstrap resamples (as in the paper)
rng(42);        % fixed seed so the intervals are reproducible

[hdr, D] = read_numeric_csv('test_predictions.csv');
patient = D(:, strcmp(hdr, 'patient'));
y = D(:, strcmp(hdr, 'y_true'));

% model names = column prefixes before _p0
models = {};
for c = 1:numel(hdr)
    tok = regexp(hdr{c}, '^(.*)_p0$', 'tokens');
    if ~isempty(tok), models{end+1} = tok{1}{1}; end %#ok<AGROW>
end

% patient-level bootstrap weights: resample patients, keep both knees of a patient together
[~, ~, pid] = unique(patient);
nP = max(pid);
W = zeros(B, nP);
for b = 1:B
    W(b, :) = accumarray(randi(nP, nP, 1), 1, [nP 1])';
end

names = {}; metric = {}; est = []; lo = []; hi = [];
preds = struct();
for m = 1:numel(models)
    P = zeros(numel(y), K);
    for g = 0:K-1
        P(:, g+1) = D(:, strcmp(hdr, sprintf('%s_p%d', models{m}, g)));
    end
    [~, pred] = max(P, [], 2);
    pred = pred - 1;                          % MATLAB indexes from 1; grades start at 0
    preds.(models{m}) = pred;
    s = knee_metrics(confusion(y, pred, K), K);
    cmsP = patient_cms(y, pred, pid, nP, K);
    for f = {'qwk', 'accuracy', 'macro_f1', 'KL1_recall', 'mae'}
        ci = [NaN NaN];
        if any(strcmp(f{1}, {'qwk', 'KL1_recall'}))
            ci = boot_ci(cmsP, W, K, f{1});
        end
        names{end+1} = models{m}; metric{end+1} = f{1}; %#ok<AGROW>
        est(end+1) = s.(f{1}); lo(end+1) = ci(1); hi(end+1) = ci(2); %#ok<AGROW>
    end
end

% paired RA-FL-bal minus FedAvg (the "H2 on test" check)
if isfield(preds, 'fedavg') && isfield(preds, 'ra_bal')
    ca = patient_cms(y, preds.fedavg, pid, nP, K);
    cb = patient_cms(y, preds.ra_bal, pid, nP, K);
    for f = {'KL1_recall', 'qwk'}
        d0 = knee_metrics(confusion(y, preds.ra_bal, K), K).(f{1}) - knee_metrics(confusion(y, preds.fedavg, K), K).(f{1});
        v = zeros(B, 1);
        for b = 1:B
            v(b) = knee_metrics(wsum(cb, W(b, :)), K).(f{1}) - knee_metrics(wsum(ca, W(b, :)), K).(f{1});
        end
        ci = pct(v, [2.5 97.5]);
        names{end+1} = 'ra_bal_minus_fedavg'; metric{end+1} = f{1}; %#ok<AGROW>
        est(end+1) = d0; lo(end+1) = ci(1); hi(end+1) = ci(2); %#ok<AGROW>
    end
end

% compare with the Python results
fprintf('%-20s %-11s %9s %9s %6s %17s %17s\n', 'model', 'metric', 'MATLAB', 'Python', 'match', 'MATLAB 95% CI', 'Python 95% CI');
nmatch = 0; ncmp = 0; maxci = 0;
haveRef = exist('python_reference.csv', 'file') == 2;
if haveRef, ref = read_reference('python_reference.csv'); end
for i = 1:numel(est)
    pe = NaN; pl = NaN; ph = NaN;
    if haveRef
        k = find(strcmp(ref.model, names{i}) & strcmp(ref.metric, metric{i}), 1);
        if ~isempty(k), pe = ref.est(k); pl = ref.lo(k); ph = ref.hi(k); end
    end
    ok = abs(est(i) - pe) < 1e-6;
    if ~isnan(pe), ncmp = ncmp + 1; nmatch = nmatch + ok; end
    if ~isnan(lo(i)) && ~isnan(pl), maxci = max([maxci, abs(lo(i) - pl), abs(hi(i) - ph)]); end
    fprintf('%-20s %-11s %9.4f %9.4f %6s   (%6.3f, %6.3f)   (%6.3f, %6.3f)\n', names{i}, metric{i}, est(i), pe, ...
        tern(ok, 'yes', 'NO'), lo(i), hi(i), pl, ph);
end
if haveRef
    fprintf('\nPoint estimates identical: %d of %d\n', nmatch, ncmp);
    fprintf('Largest CI difference: %.4f (bootstrap CIs differ slightly because MATLAB and Python draw different random samples)\n', maxci);
end

% save results
fid = fopen('matlab_results.csv', 'w');
fprintf(fid, 'model,metric,estimate,ci_low,ci_high\n');
for i = 1:numel(est)
    fprintf(fid, '%s,%s,%.6f,%.6f,%.6f\n', names{i}, metric{i}, est(i), lo(i), hi(i));
end
fclose(fid);

% confusion matrix of the first model (the final ensemble)
cm = confusion(y, preds.(models{1}), K);
fig = figure('Visible', 'off');
imagesc(cm); colormap(flipud(gray)); colorbar; axis square;
set(gca, 'XTick', 1:K, 'XTickLabel', 0:K-1, 'YTick', 1:K, 'YTickLabel', 0:K-1);
xlabel('Predicted KL grade'); ylabel('True KL grade'); title(['Internal test: ' strrep(models{1}, '_', ' ')]);
for i = 1:K
    for j = 1:K
        col = 'k'; if cm(i, j) > 0.5 * max(cm(:)), col = 'w'; end
        text(j, i, num2str(cm(i, j)), 'HorizontalAlignment', 'center', 'Color', col);
    end
end
print(fig, 'matlab_confusion_matrix.png', '-dpng', '-r150');
fprintf('\nSaved matlab_results.csv and matlab_confusion_matrix.png\n');

% =====================================================================
function cm = confusion(y, p, K)
    cm = accumarray([y + 1, p + 1], 1, [K K]);
end

function cms = patient_cms(y, p, pid, nP, K)
    % one K-by-K confusion matrix per patient, stored as rows of K*K
    idx = sub2ind([K K], y + 1, p + 1);
    cms = accumarray([pid, idx], 1, [nP, K * K]);
end

function cm = wsum(cms, w)
    cm = reshape(w * cms, sqrt(size(cms, 2)), []);
end

function ci = boot_ci(cms, W, K, f)
    v = zeros(size(W, 1), 1);
    for b = 1:size(W, 1)
        s = knee_metrics(wsum(cms, W(b, :)), K);
        v(b) = s.(f);
    end
    ci = pct(v, [2.5 97.5]);
end

function s = knee_metrics(cm, K)
    n = sum(cm(:)); tp = diag(cm);
    rows = sum(cm, 2); cols = sum(cm, 1)';
    recall = zeros(K, 1); prec = zeros(K, 1); f1 = zeros(K, 1);
    recall(rows > 0) = tp(rows > 0) ./ rows(rows > 0);
    prec(cols > 0) = tp(cols > 0) ./ cols(cols > 0);
    ok = (prec + recall) > 0;
    f1(ok) = 2 * prec(ok) .* recall(ok) ./ (prec(ok) + recall(ok));
    [I, J] = ndgrid(0:K-1, 0:K-1);
    Wq = (I - J).^2 / (K - 1)^2;              % quadratic weights
    E = rows * cols' / n;                     % counts expected by chance
    s.qwk = 1 - sum(Wq(:) .* cm(:)) / sum(Wq(:) .* E(:));
    s.accuracy = sum(tp) / n;
    s.macro_f1 = mean(f1);
    s.KL1_recall = recall(2);
    s.mae = sum(abs(I(:) - J(:)) .* cm(:)) / n;
end

function q = pct(x, p)
    % percentile with linear interpolation (same rule as numpy's default), no toolbox needed
    x = sort(x(:)); n = numel(x); q = zeros(size(p));
    for k = 1:numel(p)
        h = (n - 1) * p(k) / 100 + 1; l = floor(h); u = min(l + 1, n);
        q(k) = x(l) + (h - l) * (x(u) - x(l));
    end
end

function [hdr, D] = read_numeric_csv(file)
    fid = fopen(file, 'r');
    hdr = strsplit(strtrim(fgetl(fid)), ',');
    fclose(fid);
    D = dlmread(file, ',', 1, 0);
end

function r = read_reference(file)
    fid = fopen(file, 'r'); fgetl(fid);
    r.model = {}; r.metric = {}; r.est = []; r.lo = []; r.hi = [];
    while true
        L = fgetl(fid);
        if ~ischar(L), break; end
        c = strsplit(strtrim(L), ',');
        if numel(c) < 5, c{5} = ''; end
        r.model{end+1} = c{1}; r.metric{end+1} = c{2};
        r.est(end+1) = str2double(c{3}); r.lo(end+1) = str2double(c{4}); r.hi(end+1) = str2double(c{5});
    end
    fclose(fid);
end

function out = tern(c, a, b)
    if c, out = a; else, out = b; end
end
winopen(pwd)
