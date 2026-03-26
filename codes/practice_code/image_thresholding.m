clear
clc
close all; clf reset
directory
cd extract_images
% load up original image and convert to gray-scale
rect = [570 340 1100-570 1000-340];rota=0;thresh=40;
I_1 = imread ('Frames_0.jpg');I_3 = imcrop(imrotate(I_1,rota),rect);
I_2 = imread ('Frames_3200.jpg');I_4 = imcrop(imrotate(I_2,rota),rect);
I_5 = imsubtract(I_3,I_4);
%p = rgb2gray(P);
figure(1);imshow(I_2);impixelinfo
figure(2);imshow(I_5);impixelinfo
% detect the edge of image 'p' using the Canny algorithm
% this gives edge as 'e2'
bw = im2bw(I_4, graythresh(I_4));
e  = edge(double(bw));
fi = imfill(bw, 'holes');
%%--image masking------%
[rows, columns, numberOfColorChannels] = size(e);
centers = [308 232];radii = 50;
th = 0:pi/50:2*pi;
xunit = radii * cos(th) + centers(1);
yunit = radii * sin(th) + centers(2);
mask = poly2mask(xunit, yunit, rows, columns); 
circleImage = false(rows, columns); 
[x, y] = meshgrid(1:columns, 1:rows); 
circleImage((x - centers(1)).^2 + (y - centers(2)).^2 <= radii.^2) = true 
%circleImage = plot(xunit, yunit);
%---masking the image---%
if numberOfColorChannels == 1
	maskedImage = e; % Initialize with the entire image.
	maskedImage(~circleImage) = 0; % Zero image outside the circle mask.
else
	% Mask the image.
	maskedImage = bsxfun(@times, e, cast(mask, class(e)));
end
%%--------
figure(3);imshow(e);impixelinfo
hold on
Rmin = 3;
Rmax = 4;
h = plot(xunit, yunit,'r-');hold on
%imshow(mask)
%[centersBright, radiiBright] = imfindcircles(e,[Rmin Rmax])
%viscircles(centers, radii,'Color','b');
%hold on
%fi = imfill(bw,'holes');
%%
bw1 = im2bw(I_5, graythresh(I_5));
op = imerode(bw1,strel('disk',4));
e2 = edge(double(op));
figure(4);imshow(e2);impixelinfo
hold on
viscircles(centers, radii,'Color','b');hold on
h = plot(xunit, yunit,'r-');
%hold on
figure(5);imshow(bw1);impixelinfo
%%
bw2= im2bw(I_5,0.1);
e3 = edge(double(bw2));
figure(6);imshow(bw2),impixelinfo
hold on 
imshow(e3),
%%
BW4 = edge(bw2,'sobel');
%op1 = imerode(I_6,strel('disk',1));
%e3 = edge(double(op1));
figure(7);imshow(BW4);impixelinfo
%%
Rmin = 30;
Rmax = 40;
[centersBright, radiiBright] = imfindcircles(e,[Rmin Rmax],'ObjectPolarity','bright');
viscircles(centersBright, radiiBright,'Color','b');
figure(8);imshow(maskedImage, []);
figure(9);imshow(circleImage, []); 
figure(10);imshow(e2-circleImage)