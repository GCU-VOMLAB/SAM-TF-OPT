function final_true = hdct_saliency(input_path, output_path, hdct_root)
%HDCT_SALIENCY Compute an HDCT saliency map for one image.
%
% final_true = hdct_saliency(input_path, output_path, hdct_root)
%
% This is a parameterized adaptation of 2014-CVPR-HDCT/main.m. The HDCT
% source tree remains external to this project; input and output files may
% live anywhere. Models are cached when the function is used from a
% long-lived MATLAB session.

if nargin ~= 3
    error('hdct_saliency:InvalidArguments', ...
        'Expected input_path, output_path, and hdct_root.');
end

if exist(input_path, 'file') ~= 2
    error('hdct_saliency:InputNotFound', ...
        'Input image does not exist: %s', input_path);
end

if exist(hdct_root, 'dir') ~= 7
    error('hdct_saliency:RootNotFound', ...
        'HDCT root does not exist: %s', hdct_root);
end

persistent cached_root modelclass model
if isempty(cached_root) || ~strcmp(cached_root, hdct_root)
    % Add only runtime dependencies. Adding the whole tree also adds the
    % older VLFeat 0.9.20 documentation stubs before the 0.9.21 MEX files.
    % VLFeat 0.9.21 and the sqb-0.1 "build_64" tree only ship 64-bit MEX
    % binaries; 32-bit MATLAB needs VLFeat 0.9.20 and the 32-bit sqb-0.1
    % "build" tree instead.
    if strcmp(computer('arch'), 'win32')
        vlfeat_dir = 'vlfeat-0.9.20';
        sqb_build_dir = 'build';
    else
        vlfeat_dir = 'vlfeat-0.9.21';
        sqb_build_dir = 'build_64';
    end

    tools_root = fullfile(hdct_root, 'tools');
    addpath(tools_root);
    addpath(fullfile(tools_root, 'histogram_distance'));
    addpath(fullfile(tools_root, 'sqb-0.1', sqb_build_dir));
    run(fullfile( ...
        hdct_root, vlfeat_dir, 'toolbox', 'vl_setup.m'));

    class_data = load(fullfile(hdct_root, 'tools', 'model_class.mat'));
    global_data = load(fullfile(hdct_root, 'tools', 'Model_all_1000_5.mat'));

    if ~isfield(class_data, 'modelclass')
        error('hdct_saliency:InvalidClassModel', ...
            'model_class.mat does not contain modelclass.');
    end
    if ~isfield(global_data, 'model')
        error('hdct_saliency:InvalidGlobalModel', ...
            'Model_all_1000_5.mat does not contain model.');
    end

    modelclass = class_data.modelclass;
    model = global_data.model;
    cached_root = hdct_root;
end

im = imread(input_path);
if size(im, 3) == 1
    im(:, :, 2) = im(:, :, 1);
    im(:, :, 3) = im(:, :, 1);
elseif size(im, 3) > 3
    im = im(:, :, 1:3);
end

% Superpixel segmentation
imlab = vl_xyz2lab(vl_rgb2xyz(im));
Sp = vl_slic(im2single(imlab), 14, 100);
[Sp, N_Sp] = CheckSp(Sp);

if N_Sp < 71
    error('hdct_saliency:TooFewSuperpixels', ...
        'HDCT requires at least 71 superpixels; got %d.', N_Sp);
end

% Initial saliency features
feat = zeros(74, N_Sp);
[Features, Locpixels, distances] = LocationFeatures(Sp, N_Sp, im);
feat(1:3, :) = Features;
[Features] = ColorFeatures(Sp, N_Sp, Locpixels, im, imlab, distances);
feat(4:43, :) = Features;
[Features, loc2] = HOGFeatures(im, N_Sp, feat); %#ok<NASGU>
feat(44:74, :) = Features;

scores = SQBMatrixPredict(modelclass, single(feat'));
scores_sort = sort(scores, 'descend');
fore_thre = min(0.75, scores_sort(25));
back_thre = min(max(0.25, scores_sort(N_Sp - 70)), fore_thre);

fore = find(scores >= fore_thre);
back = find(scores < back_thre);

if numel(fore) < 25 || numel(back) < 25
    error('hdct_saliency:InsufficientSeeds', ...
        'HDCT needs at least 25 foreground and background seeds.');
end

im = im2double(im);
[alpha, TestDic] = GetResult( ...
    im, imlab, Sp, N_Sp, Locpixels, fore, back, feat(3, :)');

final_sp = TestDic * alpha;
final = zeros(size(im, 1), size(im, 2));
for i = 1:N_Sp
    final = final + (Sp == i) * final_sp(i);
end
final = (final > 1) + (final >= 0 & final <= 1) .* final;

% Location refinement features
TriFeat = zeros(N_Sp, 50);
nearest_fore = zeros(N_Sp, 25);
nearest_back = zeros(N_Sp, 25);
for i = 1:N_Sp
    [K, D] = knnsearch(feat(1:2, fore)', feat(1:2, i)', 'K', 25);
    nearest_fore(i, :) = fore(K);
    TriFeat(i, 1:25) = D;
end
for i = 1:N_Sp
    [K, D] = knnsearch(feat(1:2, back)', feat(1:2, i)', 'K', 25);
    nearest_back(i, :) = back(K);
    TriFeat(i, 26:50) = D;
end

% Color refinement features
ColFeat = zeros(N_Sp, 400);
for i = 1:N_Sp
    ColFeat(i, 1:25) = pdist2(feat(4, nearest_fore(i, :))', feat(4, i), 'euclidean')';
    ColFeat(i, 26:50) = pdist2(feat(5, nearest_fore(i, :))', feat(5, i), 'euclidean')';
    ColFeat(i, 51:75) = pdist2(feat(6, nearest_fore(i, :))', feat(6, i), 'euclidean')';
    ColFeat(i, 76:100) = pdist2(feat(7, nearest_fore(i, :))', feat(7, i), 'euclidean')';
    ColFeat(i, 101:125) = pdist2(feat(8, nearest_fore(i, :))', feat(8, i), 'euclidean')';
    ColFeat(i, 126:150) = pdist2(feat(9, nearest_fore(i, :))', feat(9, i), 'euclidean')';
    ColFeat(i, 151:175) = pdist2(feat(10, nearest_fore(i, :))', feat(10, i), 'euclidean')';
    ColFeat(i, 176:200) = pdist2(feat(11, nearest_fore(i, :))', feat(11, i), 'euclidean')';
end
for i = 1:N_Sp
    ColFeat(i, 201:225) = pdist2(feat(4, nearest_back(i, :))', feat(4, i), 'euclidean')';
    ColFeat(i, 226:250) = pdist2(feat(5, nearest_back(i, :))', feat(5, i), 'euclidean')';
    ColFeat(i, 251:275) = pdist2(feat(6, nearest_back(i, :))', feat(6, i), 'euclidean')';
    ColFeat(i, 276:300) = pdist2(feat(7, nearest_back(i, :))', feat(7, i), 'euclidean')';
    ColFeat(i, 301:325) = pdist2(feat(8, nearest_back(i, :))', feat(8, i), 'euclidean')';
    ColFeat(i, 326:350) = pdist2(feat(9, nearest_back(i, :))', feat(9, i), 'euclidean')';
    ColFeat(i, 351:375) = pdist2(feat(10, nearest_back(i, :))', feat(10, i), 'euclidean')';
    ColFeat(i, 376:400) = pdist2(feat(11, nearest_back(i, :))', feat(11, i), 'euclidean')';
end

Feature2 = [TriFeat ColFeat];
scores = SQBMatrixPredict(model, single(Feature2));

ress = zeros(size(im, 1), size(im, 2));
for i = 1:N_Sp
    ress = ress + (Sp == i) .* scores(i);
end

final_true = mat2gray(exp(0.5 .* final) + exp(0.5 * ress));

[output_dir, ~, ~] = fileparts(output_path);
if ~isempty(output_dir) && exist(output_dir, 'dir') ~= 7
    mkdir(output_dir);
end
imwrite(final_true, output_path, 'png');
end
