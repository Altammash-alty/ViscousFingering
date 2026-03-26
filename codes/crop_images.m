clc;clear all;clf reset
directory
cd extract_images
%cd 'C:\Users\niloy\OneDrive - Indian Institute of Technology Guwahati\Experimental_work\DCIM\New folder\101D5600\extract_images'
rect = load('crop_size.txt');
%%
np = strcat('frame_parameters.txt');
zdata = importdata(np);
fps = zdata.data(1);nframes = zdata.data(2);count = 0;
%%
%------read rotation angle and threshholding value---------%
mp = strcat('rota_thresh.txt');
gdata = importdata(mp);
rota = gdata.data(1);thresh = gdata.data(2);count = 0;
%%
OutVideoDir = 'process_images';
if exist(OutVideoDir, 'dir')
    display ('folder already exist')
else 
    mkdir(OutVideoDir);
end
%%
I_1 = imread ('Frames_0.jpg');I_3 = imcrop(imrotate(I_1,rota),rect);
for ii = 1:nframes-1
    jpgFileName = strcat('Frames_', num2str(count),'.jpg');
    if exist(jpgFileName, 'file')
		I_2 = imread(jpgFileName);
	else
		fprintf('File %s does not exist.\n', jpgFileName);
    end
I_4 = imcrop(imrotate(I_2,rota),rect);
I_5 = I_3-I_4;
%%---------------
greyimage = rgb2gray(I_5);
%figure(1); imshow(I_5);impixelinfo
%figure(2); imshow(I_2);impixelinfo
%figure(3); imshow(greyimage);impixelinfo
%%
bimage = greyimage>thresh;
%figure(4);imshow(bimage)
%figure(5); imshow(imrotate(I_2,-85));impixelinfo
%%
%OutVideoDir = 'extract_images';
% filename = strcat('image_123.jpg');
% fullname = fullfile(filename);
% imwrite(bimage,fullname);
 %%
 I_6 = edge(bimage,'Canny',[0.06,0.5]); %figure(6);imshow(I_6)
 filename = strcat('newframes_', num2str(count), '.jpg');
 fullname = fullfile(OutVideoDir,filename);
 imwrite(I_6,fullname);
 count = count+fps;
end