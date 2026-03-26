clc;clear all;clf reset
directory
cd extract_images
 OutVideoDir = 'process_images';
if exist(OutVideoDir, 'dir')
    display ('folder already exist')
else 
    mkdir(OutVideoDir);
end
%cd 'C:\Users\niloy\OneDrive - Indian Institute of Technology Guwahati\Experimental_work\DCIM\New folder\101D5600\extract_images'
rect = [570 340 1100-570 1000-340];rota=0;thresh=30;
I_1 = imread ('Frames_0.jpg');I_3 = imcrop(imrotate(I_1,rota),rect);
I_2 = imread ('Frames_430.jpg');I_4 = imcrop(imrotate(I_2,rota),rect);
I_5 = imsubtract(I_3,I_4);
%%---------------
greyimage = rgb2gray(I_5);
figure(1); imshow(I_5);impixelinfo
figure(2); imshow(I_2);impixelinfo
figure(3); imshow(greyimage);impixelinfo
figure(4); imshow(imrotate(I_2,rota));impixelinfo
%%
%I_4 = imrotate(bimage,-85);
%figure(3); imshow(I_4);impixelinfo
%I2 = imcrop(I,[75 68 130 112]);I2 = imcrop(I,[75 68 130 112]);
%%
bimage = greyimage>thresh;
figure(5);imshow(bimage);impixelinfo
%%
%OutVideoDir = 'extract_images';
% filename = strcat('image_123.jpg');
% fullname = fullfile(filename);
%  imwrite(bimage,fullname);
 %%
 I_6 = edge(bimage,'Canny',[0.06,0.5]); figure(6);imshow(I_6);impixelinfo
 %%
 figure(7);imshow(I_4);impixelinfo
%  filename = strcat('canny_123.jpg');
%  fullname = fullfile(filename);
%  imwrite(I_6,fullname);
 %%
 %-------save the cut diemensions-------------%
 filename = strcat('crop_size.txt');
 fullname = fullfile(OutVideoDir,filename);
fid1 = fopen(fullname,'wt');
%fid1 = fopen('crop_size_new.txt','wt');
fprintf(fid1,'%0.1f\t',rect(1,:));
fprintf(fid1,'\n');
%--------------%
V = [rota thresh];
 filename1 = strcat('rota_thresh.txt');
 fullname1 = fullfile(OutVideoDir,filename1);
fid2 = fopen(fullname1,'wt');
fprintf(fid2,'%1s\t %1s\t\t\n','rotation','thresh');
fprintf(fid1,'%0.1f\t',V(1,:));
fprintf(fid1,'\n');
fclose(fid1);