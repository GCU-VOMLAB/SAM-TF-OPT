function hdct_server(request_dir, hdct_root)
%HDCT_SERVER Process HDCT image requests in one persistent MATLAB session.
%
% Request format (request.txt):
%   line 1: request id
%   line 2: input image path
%   line 3: output saliency-map path
%
% Response format (response.txt):
%   line 1: matching request id
%   line 2: OK or ERROR
%   remaining lines: elapsed seconds or MATLAB error report

if exist(request_dir, 'dir') ~= 7
    mkdir(request_dir);
end

request_path = fullfile(request_dir, 'request.txt');
processing_path = fullfile(request_dir, 'processing.txt');
response_path = fullfile(request_dir, 'response.txt');
response_tmp_path = fullfile(request_dir, 'response.tmp');
ready_path = fullfile(request_dir, 'ready');
stop_path = fullfile(request_dir, 'stop');

delete_if_exists(request_path);
delete_if_exists(processing_path);
delete_if_exists(response_path);
delete_if_exists(response_tmp_path);
delete_if_exists(stop_path);
write_text_file(ready_path, sprintf('READY\n'));
warmed_up = false;

while exist(stop_path, 'file') ~= 2
    if exist(request_path, 'file') == 2
        [moved, message] = movefile(request_path, processing_path, 'f');
        if ~moved
            pause(0.05);
            continue;
        end

        request_id = '';
        started = tic;
        try
            fid = fopen(processing_path, 'r');
            if fid < 0
                error('hdct_server:RequestOpenFailed', ...
                    'Could not open request: %s', processing_path);
            end
            cleaner = onCleanup(@() fclose(fid));
            request_id = fgetl(fid);
            input_path = fgetl(fid);
            output_path = fgetl(fid);
            clear cleaner;

            if ~ischar(request_id) || ~ischar(input_path) || ...
                    ~ischar(output_path)
                error('hdct_server:MalformedRequest', ...
                    'Request must contain three lines.');
            end

            if ~warmed_up
                % Some legacy MEX modules initialize internal state on their
                % first invocation. Discard that map, then evaluate again so
                % every response uses the stable code path.
                hdct_saliency(input_path, output_path, hdct_root);
                warmed_up = true;
            end
            hdct_saliency(input_path, output_path, hdct_root);
            payload = sprintf('%s\nOK\n%.9f\n', ...
                request_id, toc(started));
        catch ME
            if isempty(request_id)
                request_id = 'unknown';
            end
            payload = sprintf('%s\nERROR\n%s\n', ...
                request_id, getReport(ME, 'extended'));
        end

        write_text_file(response_tmp_path, payload);
        movefile(response_tmp_path, response_path, 'f');
        delete_if_exists(processing_path);
    else
        pause(0.05);
    end
end

delete_if_exists(ready_path);
delete_if_exists(stop_path);
end


function write_text_file(path, text)
fid = fopen(path, 'w');
if fid < 0
    error('hdct_server:WriteFailed', 'Could not write: %s', path);
end
cleaner = onCleanup(@() fclose(fid));
fprintf(fid, '%s', text);
clear cleaner;
end


function delete_if_exists(path)
if exist(path, 'file') == 2
    delete(path);
end
end
