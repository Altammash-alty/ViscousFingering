clear
clc
close all; clf reset
directory
cd extract_images
% load up original image and convert to gray-scale
rect = [350.0	200.0	950.0	770.0];rota=0;thresh=40;
centers = [486.0	401.0];radii = 80;
start = 0;
startimage = strcat('Frames_', num2str(start),'.jpg');
I_1 = imread(startimage);I_3 = imcrop(imrotate(I_1,rota),rect);
I_2 = imread ('Frames_1690.jpg');I_4 = imcrop(imrotate(I_2,rota),rect);
I_5 = imsubtract(I_3,I_4);
%p = rgb2gray(P);
%-----show original image and th substracted image----%
figure(1);imshow(I_2);impixelinfo
figure(2);
subplot(1,2,1)
imshow(I_4);impixelinfo
title ('original image')
subplot(1,2,2)
imshow(I_5);impixelinfo
title('subtracted image')
%%
%--image masking------%
[rows, columns, numberOfColorChannels] = size(I_5);
%---center and radius of the image--------%
th = 0:pi/50:2*pi;
xunit = radii * cos(th) + centers(1);
yunit = radii * sin(th) + centers(2);
mask = poly2mask(xunit, yunit, rows, columns);
%----mask creation-------%
circleImage = false(rows, columns); 
[x, y] = meshgrid(1:columns, 1:rows); 
circleImage((x - centers(1)).^2 + (y - centers(2)).^2 <= radii.^2) = true; 
%%
%---work directly on the image---you can skip this part----%
bw = im2bw(I_4, graythresh(I_4));
e  = edge(double(bw));
fi = imfill(bw, 'holes');
maskedImage1 = e-circleImage;
%---masking the image---%
figure(3);
subplot(1,3,1)
imshow(bw), impixelinfo
title('binary image')
subplot(1,3,2)
imshow(e);impixelinfo
hold on
h = plot(xunit, yunit,'r-');hold on
title('edge with the mask')
subplot(1,3,3)
imshow (maskedImage1)
title ('masked image')
%%
%---work on the subtrcated image---this is the improved version---%
bw1 = im2bw(I_5, graythresh(I_5));
op = imerode(bw1,strel('disk',4));
e2 = edge(double(op));
maskedImage = e2-circleImage;
figure(4);
subplot(1,3,1)
imshow(bw1); impixelinfo
%----------%
title('binary image')
subplot(1,3,2)
imshow(e2);impixelinfo
hold on
%viscircles(centers, radii,'Color','b');hold on
h1 = plot(xunit, yunit,'r-');
title('edge with the mask')
%--------------%
subplot(1,3,3)
imshow(maskedImage);
title ('masked image')
%%
figure(5);imshow(circleImage, []);
title ('circular mask')
%----save the mask-----%
filename = strcat('mask.jpg');
fullname = fullfile(filename);
imwrite(circleImage,fullname);
%%
 %-------save the cut diemensions-------------%
 filename = strcat('crop_size.txt');
 fullname = fullfile(filename);
 fid1 = fopen(fullname,'wt');
 fprintf(fid1,'%0.1f\t',rect(1,:));
 fprintf(fid1,'\n');
 %--save the circle dimensions-------%
 %--------------%
V = [centers radii rota start];
filename1 = strcat('mask_dim.txt');
fullname1 = fullfile(filename1);
fid2 = fopen(fullname1,'wt');
fprintf(fid2,'%1s\t\t %1s\t %1s\t %1s\t %1s\t\t\n','Xcenter','Ycenter','radii','rotation', 'startimage');
fprintf(fid2,'%0.1f\t',V(1,:));
fprintf(fid2,'\n');
fclose(fid2);