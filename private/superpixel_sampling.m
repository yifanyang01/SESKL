function idx = superpixel_sampling(importance,L,N)
% III-C, Eq. (11): superpixel mass distribution and conditional uniform draw.
% L is the shared partition from Eq. (9); importance follows Eq. (8).
% Returns N linear pixel indices sampled with replacement.

[row,col]=size(L);

num_sp=max(L(:));

idx=[];

sp_pixels=cell(num_sp,1);

for i=1:num_sp
    sp_pixels{i}=find(L==i);
end

% Eq. (11): aggregate pixel importance into superpixel mass.
prob_sp=zeros(num_sp,1);

for i=1:num_sp
    prob_sp(i)=sum(importance(sp_pixels{i}));
end

prob_sp=prob_sp/sum(prob_sp);

% Inverse-CDF region selection; then uniform within-region sampling.
cdf=cumsum(prob_sp);
cdf(end)=1;

for i=1:N
    
    r=rand;
    
    sp=find(cdf>=r,1);
    
    pixels=sp_pixels{sp};
    
    idx=[idx; pixels(randi(length(pixels)))];
    
end

end