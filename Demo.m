function results = Demo(dataDirectory, seeds)
root = fileparts(mfilename('fullpath'));
if nargin < 1 || isempty(dataDirectory), dataDirectory = fullfile(root,'Dataset'); end
if nargin < 2 || isempty(seeds), seeds = [0 1 2 3 4]; end
validateattributes(seeds, {'numeric'}, {'real','finite','integer','nonnegative','nonempty','<=',2^32-1});
addpath(fullfile(root,'third_party','libsvm','matlab'));
a = load(fullfile(dataDirectory,'Indian_pines_corrected.mat'));
b = load(fullfile(dataDirectory,'Indian_pines_gt.mat'));
counts = [5 143 83 24 48 73 3 48 2 97 245 59 20 126 39 9];
labels = b.indian_pines_gt;
for c = 1:numel(counts)
    assert(nnz(labels==c)>counts(c), 'Each class must retain at least one test pixel.');
end
seedList = double(seeds(:));
nRuns = numel(seedList);
values = zeros(nRuns,7);
perClass = zeros(nRuns,numel(counts));
results.seedMatrix = seeds;
results.confusion = cell(nRuns,1);
for run = 1:nRuns
    fprintf('\nRun %d/%d, seed = %g\n',run,nRuns,seedList(run));
    out = seskl_model(a.indian_pines_corrected,labels,counts,seedList(run),false);
    C = accumarray([out.testLabels,out.testPrediction],1,[numel(counts),numel(counts)]);
    n = sum(C(:));
    oa = sum(diag(C))/n;
    ca = diag(C)./sum(C,2);
    pe = (sum(C,2)'*sum(C,1)')/n^2;
    if pe == 1, kappa = NaN; else, kappa = (oa-pe)/(1-pe); end
    perClass(run,:) = 100*ca';
    values(run,:) = [100*oa,100*mean(ca),kappa,out.timing.total, ...
        out.timing.train,out.timing.test,out.timing.svmTrain];
    results.confusion{run} = C;
    fprintf('OA %.4f%% | AA %.4f%% | Kappa %.6f\n',values(run,1:3));
    fprintf('Total %.4fs | Train %.4fs | Test %.4fs | SVM fit %.4fs\n',values(run,4:7));
    disp(table((1:numel(counts))',perClass(run,:)', 'VariableNames',{'Class','Accuracy_percent'}));
    clear out;
end
names = {'OA_percent','AA_percent','Kappa','Total_s','Train_s','Test_s','SVMTrain_s'};
results.runs = [table(seedList,'VariableNames',{'Seed'}),array2table(values,'VariableNames',names)];
results.summary = array2table([mean(values,1);std(values,0,1)], ...
    'VariableNames',names,'RowNames',{'Mean','Std'});
results.classSummary = table((1:numel(counts))',mean(perClass,1)',std(perClass,0,1)', ...
    'VariableNames',{'Class','Mean_percent','Std_percent'});
fprintf('\nAll runs:\n'); disp(results.runs);
fprintf('Across-seed mean and sample standard deviation:\n'); disp(results.summary);
fprintf('Per-class mean and sample standard deviation:\n'); disp(results.classSummary);
if nargout == 0
    clear results;
end
end
