#!/bin/bash
# usage: search_videos.sh "query"
timeout 60 yt-dlp --flat-playlist --print "%(id)s | %(title)s | %(channel)s | %(duration)s" "ytsearch6:$1" 2>/dev/null
