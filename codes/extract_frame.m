clc;clear all;clf reset
directory
%--read te videofile---%
vidObj = VideoReader('DSC_0009.mov');
nf = round(vidObj.FrameRate);
%--------enter the start frame  and end time (in sec)----------%
starttime = 0; finishtime = 1*60;FPS=10;
%starttime = 60; finishtime = 3*60;FPS=60;
numframes = vidObj.NumberOfFrames;
framestart = starttime*nf;finish=finishtime*nf;
%------------------------------------------------------%
k=framestart;
OutVideoDir = 'extract_images';
if exist(OutVideoDir, 'dir')
    display ('folder already exist')
else 
    mkdir(OutVideoDir);
end
%%
for ii = framestart:FPS:finish
        if ii>=finish
            ii= finish;
            vidFrame = read(vidObj,ii);
            filename = strcat('Frames_', num2str(ii), '.jpg');
            fullname = fullfile(OutVideoDir,filename);
            imwrite(vidFrame,fullname);
            break
        elseif ii == 0
            vidFrame = read(vidObj,ii+1);
%             filename = strcat('Frames_', num2str(ii), '.jpg');
%             fullname = fullfile(OutVideoDir,filename);
%             imwrite(vidFrame,fullname);
        else
            vidFrame = read(vidObj,ii);
%             filename = strcat('Frames_', num2str(ii), '.jpg');
%             fullname = fullfile(OutVideoDir,filename);
%             imwrite(vidFrame,fullname);
            k = k+FPS;
        end
        filename = strcat('Frames_', num2str(ii), '.jpg');
        fullname = fullfile(OutVideoDir,filename);
        imwrite(vidFrame,fullname);
end
%%
%-------save the data-------------%
npara= [FPS framestart finish nf];
f = strcat('frame_parameters.txt');
fullname = fullfile(OutVideoDir,f);
if exist(fullname, 'file')
		f = strcat('frame_parameters_1.txt');
        fullname = fullfile(OutVideoDir,f);
	else
		fprintf('File %s does not exist.\n', fullname);
    end
fid1 = fopen(fullname,'wt');
fprintf(fid1,'%1s\t %1s\t %1s\t %1s\t\t\n','FPS','start','end','vidframerate');
fprintf(fid1,'%0.1f\t',npara(1,:));
fprintf(fid1,'\n');
fclose(fid1);
%%