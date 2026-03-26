clc;clear all;clf reset
directory
vidObj = VideoReader('DSC_0011.mov');
nf = round(vidObj.FrameRate);numframes = vidObj.NumFrames;
%---put the time in 
framestrt = 0;start=0;finish=200;FPS=10;time = FPS*(1/nf);vidObj.CurrentTime = start;k=framestrt;
OutVideoDir = 'extract_images_2';
if exist(OutVideoDir, 'dir')
    display ('folder already exist')
else 
    mkdir(OutVideoDir);
end
%%
for ii=1:FPS:finish
%while hasFrame(vidObj)
    vidFrame = readFrame(vidObj);
    filename = strcat('Frames_', num2str(k), '.jpg');
    fullname = fullfile(OutVideoDir,filename);
    imwrite(vidFrame,fullname);
    %if vidObj.CurrentTime>= vidObj.Duration
    if vidObj.CurrentTime>= finish-1
        vidObj.CurrentTime= finish;
        vidFrame = readFrame(vidObj);
        k=k+FPS;
        filename = strcat('Frames_',num2str(k),'.jpg');
        fullname = fullfile(OutVideoDir,filename);
        imwrite(vidFrame,fullname);
        break
    else
        k = k+FPS;vidObj.CurrentTime=vidObj.CurrentTime+time;
    end
end
%%
%-------save the data-------------%
npara= [FPS framestrt k nf];
f = strcat('frame_parameters_1.txt');
fullname = fullfile(OutVideoDir,f);
fid1 = fopen(fullname,'wt');
fprintf(fid1,'%1s\t %1s\t %1s\t %1s\t\t\n','FPS','start','end','videoframerate');
fprintf(fid1,'%0.1f\t',npara(1,:));
fprintf(fid1,'\n');
fclose(fid1);
%%