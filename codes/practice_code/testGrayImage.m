clc;    % Clear the command window.
close all;  % Close all figures (except those of imtool.)
clear;  % Erase all existing variables. Or clearvars if you want.
workspace;  % Make sure the workspace panel is showing.
format long g;
format compact;
fontSize = 20;

%===============================================================================
% Read in gray scale demo image.
folder = pwd; % Determine where demo folder is (works with all versions).
baseFileName = 'in.jpg';
baseFileName = '3.jpg';
% Get the full filename, with path prepended.
fullFileName = fullfile(folder, baseFileName);
% Check if file exists.
if ~exist(fullFileName, 'file')
	% The file doesn't exist -- didn't find it there in that folder.  
	% Check the entire search path (other folders) for the file by stripping off the folder.
	fullFileNameOnSearchPath = baseFileName; % No path this time.
	if ~exist(fullFileNameOnSearchPath, 'file')
		% Still didn't find it.  Alert user.
		errorMessage = sprintf('Error: %s does not exist in the search path folders.', fullFileName);
		uiwait(warndlg(errorMessage));
		return;
	end
end
rgbImage = imread(fullFileName);
% Display the image.
subplot(2, 3, 1);
imshow(rgbImage, []);
title('Original Image', 'FontSize', fontSize, 'Interpreter', 'None');
axis('on', 'image');
hp = impixelinfo();

% Get the dimensions of the image.  
% numberOfColorChannels should be = 1 for a gray scale image, and 3 for an RGB color image.
[rows, columns, numberOfColorChannels] = size(rgbImage)
if numberOfColorChannels > 1
	% It's not really gray scale like we expected - it's color.
	% Use weighted sum of ALL channels to create a gray scale image.
% 	grayImage = rgb2gray(rgbImage); 
	% ALTERNATE METHOD: Convert it to gray scale by taking only the green channel,
	% which in a typical snapshot will be the least noisy channel.
	grayImage = rgbImage(:, :, 1); % Take blue channel.
else
	grayImage = rgbImage; % It's already gray scale.
end
% Now it's gray scale with range of 0 to 255.

% Display the histogram
subplot(2, 3, 2);
imhist(grayImage);
grid on;
title('Histogram', 'FontSize', fontSize, 'Interpreter', 'None');

%------------------------------------------------------------------------------
% Set up figure properties:
% Enlarge figure to full screen.
set(gcf, 'Units', 'Normalized', 'OuterPosition', [0, 0.04, 1, 0.96]);
% Get rid of tool bar and pulldown menus that are along top of figure.
% set(gcf, 'Toolbar', 'none', 'Menu', 'none');
% Give a name to the title bar.
set(gcf, 'Name', 'Demo by ImageAnalyst', 'NumberTitle', 'Off') 
drawnow;

%=============================================================================
% Now we have our binary image and we can begin the algorithm!
thresholdValue = 75;
binaryImage = grayImage > thresholdValue;
binaryImage = bwareafilt(binaryImage, 1);
% Put a line at the threshold over the histogram.
line([thresholdValue, thresholdValue], ylim, 'Color', 'r', 'LineWidth', 2);

% Fill holes.
binaryImage = imfill(binaryImage, 'holes');
% Smooth boundaries
binaryImage = conv2(binaryImage, ones(21)/21^2, 'same') > 0.5;
subplot(2, 3, 3);
imshow(binaryImage, []);
title('Binary Image', 'FontSize', fontSize, 'Interpreter', 'None');
axis('on', 'image');
impixelinfo;

% Invert and keep eroding until there are two blobs.
binaryImage = ~binaryImage;
[~, numBlobs] = bwlabel(binaryImage);
stepSize = 1;
while numBlobs == 1
	stepSize = stepSize + 10;
	se = strel('disk', stepSize, 0);
	bw = imerode(binaryImage, se);
	imshow(bw);
	drawnow;
	[~, numBlobs] = bwlabel(bw);
end
% Get rid of outer blob
binaryImage = imclearborder(bw);
% Dilate the same amount back to the original size.
se = strel('disk', stepSize - 10, 0);
binaryImage = imdilate(binaryImage, se);
imshow(binaryImage);
title('Mask Image', 'FontSize', fontSize, 'Interpreter', 'None');

% Find circles  Doesn't seem to work because they're not circular enough.
% [centers, radii, metric]  = imfindcircles(binaryImage, [115; 222], 'Sensitivity', 0.95, 'Method', 'twostage')

% Get boundaries
boundaries = bwboundaries(binaryImage);
x = boundaries{1}(:, 2);
y = boundaries{1}(:, 1);
subplot(2, 3, 4);
% Display the image with boundary over it.
imshow(grayImage, []);
title('Original Image with inner boundary', 'FontSize', fontSize, 'Interpreter', 'None');
axis on;
hp = impixelinfo();
hold on;
plot(x, y, 'r-', 'LineWidth', 2);
axis('on', 'image');
hold on;

% Erase image inside mask.
grayImage(binaryImage) = 0;

% Display the masked image.
subplot(2, 3, 5);
imshow(grayImage, []);
title('Masked Image', 'FontSize', fontSize, 'Interpreter', 'None');
axis on;
hp = impixelinfo();

