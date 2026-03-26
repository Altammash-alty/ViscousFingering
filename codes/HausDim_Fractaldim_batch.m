clc;clear all;clf reset;close all
directory
cd extract_images
E=0.01;G=1;repetition = 1;
%%
np = strcat('frame_parameters.txt');
%np = strcat('frame_parameters_',num2str(repetition),'.txt');
zdata = importdata(np);
FPS = zdata.data(1);framestart = zdata.data(2);finish = zdata.data(3);vidframerate = zdata.data(4);dimcount = 1;
%%
%-------
for ii = framestart:FPS:finish
%for ii = 420:FPS:450
    %---set all the variable to 0-----------%
    %clearvars -except count FPS finish framestart ii dimcount np FracD time
    jpgFileName = strcat('process_images/newframes_', num2str(ii),'.jpg');
    if exist(jpgFileName, 'file')
		I = imread(fullfile(jpgFileName));
	else
		fprintf('File %s does not exist.\n', jpgFileName);
    end
    %%
    %--hausdriff frcatal calculation--------%
    % Pad the image with background pixels so that its dimensions are a power of 2.
    maxDim = max(size(I));
    newDimSize = 2^ceil(log2(maxDim)); %----round off to nearest integer---%
    rowPad = newDimSize - size(I, 1);
    colPad = newDimSize - size(I, 2);
    I = padarray(I, [rowPad, colPad], 'post');%

    boxCounts = zeros(1, ceil(log2(maxDim)));
    resolutions = zeros(1, ceil(log2(maxDim)));
    
    boxSize = size(I, 1);
    boxesPerDim = 1;
    idx = 0;
    while boxSize >= 1
        boxCount = 0;
        
        for boxRow = 1:boxesPerDim
            for boxCol = 1:boxesPerDim
                minRow = (boxRow - 1) * boxSize + 1;
                maxRow = boxRow * boxSize;
                minCol = (boxCol - 1) * boxSize + 1;
                maxCol = boxCol * boxSize;
                
                objFound = false;
                for row = minRow:maxRow
                    for col = minCol:maxCol
                        if I(row, col)
                            boxCount = boxCount + 1;
                            objFound = true; % Break from nested loop.
                        end;
                        
                        if objFound
                            break; % Break from nested loop.
                        end;
                    end;
                    
                    if objFound
                        break; % Break from nested loop.
                    end;
                end;
            end;
        end;
        
        idx = idx + 1;
        boxCounts(idx) = boxCount;
        resolutions(idx) = 1 / boxSize;
        
        boxesPerDim = boxesPerDim * 2;
        boxSize = boxSize / 2;
    end;
    
    D = polyfit(log(resolutions), log(boxCounts), 1);
    FracD(dimcount) = D(1);time(dimcount)=ii/vidframerate;
    dimcount = dimcount+1;
end
%%
%------------------------------%
FracDtime = figure(1);
clf reset
plot1 = plot (time,FracD,'k-o');
hold
%--------remove the 'fitted curve' text from the figure----------%
legend('hide');
%title ('present study');
xlh = xlabel('\bf{Time (sec)}','Fontsize',16,'Fontname','Times New Roman');
ylh = ylabel('\bf{Fractal Dimension}','Fontsize',16,'Fontname','Times New Roman');
%hleg1 = legend([plot1 plot2 ],'Gaussian','Wooding');
%set(hleg1,'EdgeColor','White');
%set(gca,'YDir','reverse');
%daspect([1 1 1])
%xlim([cx(1) cx(lcx)]);
a = findobj(gcf); % get the handles associated with the current figure
allaxes=findall(a,'Type','axes');
alllines=findall(a,'Type','line');
alltext=findall(a,'Type','text');
set(allaxes,'FontName','Times New Roman','FontWeight','Bold','LineWidth',1,...
 'FontSize',16);
set(alllines,'Linewidth',1);
set(alltext,'FontWeight','Bold','FontSize',16,'Interpreter','latex');
axesH = gca;
axesH.XAxis.TickLabelInterpreter = 'latex';
axesH.XAxis.TickLabelFormat      = '\\textbf{%g}';
axesH.YAxis.TickLabelInterpreter = 'latex';
axesH.YAxis.TickLabelFormat      = '\\textbf{%g}';
set(gcf,'color','w');
axis on
box on
pbaspect([1.25 1 1]);
%%
 %-------save the Frcatal diemensions with time-------------%
 outdir = strcat('result_G',num2str(G),'_E',num2str(E));
 mkdir(outdir);
 V = [time' FracD'];
 filename = strcat('FracD_time_G',num2str(G),'_E',num2str(E),'.txt');
 fullname = fullfile(outdir,filename);
 if exist(fullname, 'file')
		filename = strcat('FracD_time_G',num2str(G),'_E',num2str(E),'_2','.txt');
        fullname = fullfile(outdir,filename);
	else
		fprintf('File does %s not exist.\n', fullname);
    end
 fid1 = fopen(fullname,'wt');
 fprintf(fid1,'%5s\t %4s\t\t\n','Time','FD');
 for i = 1:size(V,1)
    fprintf(fid1,'%3.3f\t %3.4f\t\t\t',V(i,:));
    fprintf(fid1,'\n');
 end
fclose(fid1);
%%
%----save figure------%
f = strcat('FracD_time_G',num2str(G),'_E',num2str(E),'.fig');
fullname1 = fullfile(outdir,f);
if exist(fullname1, 'file')
		f = strcat('FracD_time_G',num2str(G),'_E',num2str(E),'_2','.fig');
        fullname1 = fullfile(outdir,f);
	else
		fprintf('File does not exist.\n', fullname1);
    end

savefig(FracDtime,fullname1);