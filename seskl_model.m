function output = seskl_model(Data, labels, trainCounts, seed, predictFullScene)
% Timing excludes input checks; feature learning is transductive (Section III).
if nargin < 5, predictFullScene = true; end
if nargin < 4, seed = 1; end
validateattributes(Data, {'numeric'}, {'real','finite','nonempty'});
validateattributes(labels, {'numeric'}, {'real','finite','integer','nonnegative'});
assert(isequal(size(labels), [size(Data,1),size(Data,2)]), 'Label dimensions mismatch.');
classes = unique(labels(labels>0));
assert(isequal(classes(:), (1:max(labels(:)))'), 'Classes must be contiguous starting at 1.');
validateattributes(trainCounts, {'numeric'}, {'vector','integer','positive','numel',numel(classes)});
for c = 1:numel(classes)
    assert(trainCounts(c) <= nnz(labels==c), 'Insufficient labeled pixels.');
end
assert(size(Data,3)>=10, 'At least 10 spectral bands required.');
assert(exist('svmtrain','file')==3 && exist('svmpredict','file')==3, 'Build and add LIBSVM MATLAB bindings first.');
previousRng = rng; cleanup = onCleanup(@() rng(previousRng));
rng(seed,'twister');
runTimer = tic;
featureTimer = tic;
Data = double(Data);
[row,col,num_feature] = size(Data);

Label = double(labels(:));
num_class = max(Label);

%% L2 normalization

X = reshape(Data,row*col,num_feature);
X = bsxfun(@rdivide,X,sqrt(sum(X.^2,2))+eps);
Data = reshape(X,row,col,num_feature);

%% Gaussian smoothing
for b=1:num_feature
    Data(:,:,b)=imgaussfilt(Data(:,:,b),1);
end

%% Multi-scale hierarchical kernel-learning configuration

num_PC = 10;
Layernum = 3;

K = 25;
Ncand = 250;
ratio_guided = 0.85;

epsilon = 0.01;

patch_sizes = [13 21 29];
num_branch = length(patch_sizes);

alpha = 0.5;
beta  = 0.4;
gamma = 0.1;

X_MNF = MNF_transform(Data,num_PC);



mean_img = mean(Data,3);

num_sp = 1000;

[L,~] = superpixels(mean_img,num_sp);



Feature_all = [];

%% Multi-scale hierarchical explicit kernel learning

for b = 1:num_branch
    
    w = patch_sizes(b);
    win_inter = (w-1)/2; 
    
    disp(['Scale ',num2str(w)])
    
    StackFeature = cell(Layernum,1);
    
    for l=1:Layernum
        
        disp(['Layer ',num2str(l)])
        
        if l==1
            XPCA = X_MNF;
        else
            XPCA = PCANorm(StackFeature{l-1}.feature,num_PC);
        end
        
        
        covX = cov(XPCA);
        [U,S,~] = svd(covX);
        
        W = U*diag(sqrt(1./(diag(S)+epsilon)))*U';
        
        XPCA = XPCA*W;
        
        XPCA = bsxfun(@rdivide,...
            bsxfun(@minus,XPCA,mean(XPCA)),std(XPCA)+eps);
        
        XPCA_img = reshape(XPCA,row,col,num_PC);

        
        X_extension = MirrowCut(XPCA_img,win_inter);
        
        %% channel/spatial/local variation map
        
        importance = compute_importance_map(XPCA_img,alpha,beta,gamma);
        
        importance = importance(:);
        
        importance = importance/sum(importance); 
        %% Superpixel-guided plus uniform sampling
        
        Nguided = round(Ncand * ratio_guided);
        Nrandom = Ncand - Nguided;
        
        guided_idx = superpixel_sampling(importance,L,Nguided);
        
        total_pixel = row * col;
        random_idx = randi(total_pixel, Nrandom, 1);
        
        candidate_idx = [guided_idx; random_idx];

        candidate_patches = zeros(w*w*num_PC,Ncand);
        
        for i=1:Ncand
            
            c = ceil(candidate_idx(i)/row);
            r = candidate_idx(i)-(c-1)*row;
            
            patch = X_extension(r:r+2*win_inter,...
                c:c+2*win_inter,:);
            
            candidate_patches(:,i) = patch(:);
            
        end
        
        %% Explicit kernels from K-means cluster centers
        
        [~,C] = kmeans(candidate_patches',K,...
            'MaxIter',200,'Start','plus');
        
        centroids = C';
        
        StackFeature{l}.centroids = centroids;
        
        StackFeature{l}.feature = extract_features(...
            X_extension,centroids);
        
    end

    X_branch=[];
    
    for i=1:Layernum
        X_branch=[X_branch StackFeature{i}.feature];
    end
    
    Feature_all=[Feature_all X_branch];
    
end

%% Fuse hierarchical and auxiliary spectral features

Feature_all=[PCANorm(Feature_all,15) X_MNF];

Feature_all=[Feature_all PCANorm(reshape(Data,row*col,num_feature),10)];

meanX=mean(Feature_all);
stdX=std(Feature_all)+eps;

Feature_all=bsxfun(@rdivide,...
    bsxfun(@minus,Feature_all,meanX),stdX);

featureSeconds = toc(featureTimer);
trainTimer = tic;
trainIndices = [];
X_train=[];

y_train=[];


for i=1:num_class
    
    index=find(Label==i);
    
    perm=randperm(length(index));
    
    train_num=trainCounts(i);
    trainIndices = [trainIndices; index(perm(1:train_num))];
    
    X_train=[X_train;Feature_all(index(perm(1:train_num)),:)];
    y_train=[y_train;Label(index(perm(1:train_num)))];
    
end

svm_c=1024; 
svm_gamma=2^-6; 

option=['-c ',num2str(svm_c),' -g ',num2str(svm_gamma)]; 
model=svmtrain(y_train,X_train,option);
svmTrainSeconds = toc(trainTimer);
testIndices = find(Label > 0);
testIndices(ismember(testIndices,trainIndices)) = [];
assert(~isempty(testIndices), 'No held-out labeled pixels remain for evaluation.');
% III-D after Eq. (22): evaluate only held-out labels, never training pixels.
testTimer = tic;
[testPrediction,~,~] = svmpredict(Label(testIndices),Feature_all(testIndices,:),model,'-q');
testSeconds = toc(testTimer);
output.testPrediction = testPrediction;
output.testLabels = Label(testIndices);
output.trainIndices = trainIndices;
output.testIndices = testIndices;
output.timing.feature = featureSeconds;
output.timing.svmTrain = svmTrainSeconds;
output.timing.train = featureSeconds + svmTrainSeconds;
output.timing.test = testSeconds;
output.timing.total = toc(runTimer);
% Optional mapping is excluded from evaluation timing; Demo disables it.
output.prediction = [];
if predictFullScene
    [prediction,~,~]=svmpredict(zeros(row*col,1),Feature_all,model,'-q');
    output.prediction = reshape(prediction,row,col);
end
output.classifier = model;
output.features = Feature_all;
end
