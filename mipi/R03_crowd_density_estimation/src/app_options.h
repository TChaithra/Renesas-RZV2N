/***********************************************************************************************************************
* File Name    : app_options.h
* Description  : Command line options shared by the MIPI applications.
***********************************************************************************************************************/
#ifndef APP_OPTIONS_H
#define APP_OPTIONS_H

#include <cstdio>
#include <cstdlib>
#include <string>

struct AppOptions
{
    std::string source;          /* Empty: auto-detect the MIPI camera */
    std::string lens = "lens1";  /* Lens name sent to smartip_engine */
    int zmq_port = 5557;         /* Relayed to 5555 by ai_engine.py */
    int drpai_freq = 0;          /* 0: application default */
    bool headless = true;        /* true: ZMQ only, false: HDMI window */
};

inline bool parse_app_options(int argc, char* argv[], AppOptions& options)
{
    for (int i = 1; i < argc; i++)
    {
        const std::string arg = argv[i];
        const int number = atoi(arg.c_str());

        if (arg == "--gui" || arg == "-g")
        {
            options.headless = false;
        }
        else if (arg == "--headless")
        {
            options.headless = true;
        }
        else if (arg.rfind("--lens=", 0) == 0 && arg.size() > 7)
        {
            options.lens = arg.substr(7);
        }
        else if (arg.rfind("--zmq-port=", 0) == 0 && atoi(arg.c_str() + 11) > 0)
        {
            options.zmq_port = atoi(arg.c_str() + 11);
        }
        else if (arg[0] == '/')
        {
            options.source = arg;
        }
        else if (1 <= number && 127 >= number)
        {
            options.drpai_freq = number;
        }
        else
        {
            fprintf(stderr,
                    "[ERROR] Invalid argument: %s\n"
                    "Usage: %s [SOURCE] [--gui] [--lens=lens1] [--zmq-port=5557] [DRP-AI freq 1..127]\n"
                    "  SOURCE: /dev/video0fr | /tmp/gst_shm/lens1_raw.sock | /dev/videoN (USB)\n"
                    "          Default: first MIPI camera found.\n",
                    arg.c_str(), argv[0]);
            return false;
        }
    }
    return true;
}

#endif  // APP_OPTIONS_H
