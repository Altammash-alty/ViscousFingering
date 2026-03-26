clc;clear all;clf reset
directory
cd extract_images
process_time = 1;
%cd 'C:\Users\niloy\OneDrive - Indian Institute of Technology Guwahati\Experimental_work\DCIM\New folder\101D5600\extract_images'
rect = load('crop_size.txt');
%%
%np = strcat('frame_parameters.txt');
np = strcat('frame_parameters_',num2str(process_time),'.txt');
zdata = importdata(np);
FPS = zdata.data(1);framestart = zdata.data(2);finish = zdata.data(3);
%%
%------read rotation angle and startimage value---------%
mp = strcat('mask_dim.txt');
gdata = importdata(mp);
rota = gdata.data(4);start = gdata.data(5);
%%
OutVideoDir = 'process_images';
if exist(OutVideoDir, 'dir')
    display ('folder already exist')
else 
    mkdir(OutVideoDir);
end
%%
%-----read the mask-%
mask = imread('mask.jpg');
%--read the initial image-----%
startimage = strcat('Frames_', num2str(start),'.jpg');
I_1 = imread(startimage);I_3 = imcrop(imrotate(I_1,rota),rect);
for ii = framestart:FPS:finish
    jpgFileName = strcat('Frames_', num2str(ii),'.jpg');
    if exist(jpgFileName, 'file')
		I_2 = imread(jpgFileName);
	else
		fprintf('File %s does not exist.\n', jpgFileName);
    end
I_4 = imcrop(imrotate(I_2,rota),rect);
I_5 = I_3-I_4;
%%---------------
%---work on the subtrcated image---this is the improved version---%
bw1 = im2bw(I_5, graythresh(I_5));
op = imerode(bw1,strel('disk',4));
e2 = edge(double(op));
maskedImage = e2-double(mask);
 %%
 filename = strcat('newframes_', num2str(ii), '.jpg');
 fullname = fullfile(OutVideoDir,filename);
 imwrite(maskedImage,fullname);
end