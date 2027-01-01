import os
import webbrowser

os.environ['GRADIO_ANALYTICS_ENABLED'] = 'False'    # must be set before importing gradio
import gradio as gr

from analyse import VideoProblem, analyse_video

LOOK = {'ai': ('⚠', '#a32020', '#fdecec', 'AI-made'),
        'real': ('✓', '#0b6b2b', '#e8f6ec', 'Real'),
        'not_sure': ('?', '#7a5200', '#fff5da', 'Not sure')}

PROBLEMS = {'none': ('पहिले भिडियो छान्नुहोस्।', 'Choose a video first.'),
            'big': ('भिडियो १०० MB भन्दा सानो हुनुपर्छ।', 'The video must be smaller than 100 MB.'),
            'long': ('भिडियो ६० सेकेन्डभन्दा छोटो हुनुपर्छ।', 'The video must be shorter than 60 seconds.'),
            'short': ('भिडियो धेरै छोटो छ।', 'The video is too short.'),
            'broken': ('यो भिडियो खोल्न सकिएन। अर्को फाइल प्रयास गर्नुहोस्।',
                       'This video could not be opened. Try another file.')}


def box(colour, background, inside):
    # without !important the text turns white in dark mode
    name = 'box' + colour[1:]
    return (f'<style>.{name}, .{name} * {{color: {colour} !important}}</style>'
            f'<div class="{name}" style="background:{background};color:{colour};padding:20px 24px;'
            f'border-radius:10px;line-height:1.6">{inside}</div>')


def problem(name):
    nepali, english = PROBLEMS[name]
    return (box('#333333', '#efefef', f'<div style="font-size:20px">{nepali}</div><div>{english}</div>'),
            None, None, '')


def check(video):
    if not video:
        return problem('none')
    try:
        r = analyse_video(video)
    except VideoProblem as reason:
        return problem(str(reason))
    except Exception as error:
        print('Unexpected problem:', repr(error))
        return problem('broken')
    sign, colour, background, english = LOOK[r['answer']]
    answer = box(colour, background,
        f'<div style="font-size:26px;font-weight:700">{sign} {r["sentence"]}</div>'
        f'<div style="font-size:16px">{english}</div>'
        f'<div style="font-size:18px;margin-top:10px">AI ले बनाएको सम्भावना: <b>{r["chance_ai"]:.0%}</b></div>'
        f'<div style="font-size:15px;margin-top:10px;color:#333333">{r["warning"]}</div>')
    start, end = r['worst_piece']
    details = (f'The pictures are from the most suspicious part, {start:.0f} to {end:.0f} seconds. '
               f'Red areas influenced the model most. They do not prove that the area is fake. '
               f'Checked in {r["seconds"]:.0f} seconds.')
    return answer, r['timeline'], r['pictures'], details


with gr.Blocks(title='SatyaLens', analytics_enabled=False, delete_cache=(600, 600)) as page:
    gr.Markdown('# SatyaLens\n### यो भिडियो वास्तविक हो कि AI ले बनाएको हो?\n'
                'Upload a video of up to 60 seconds and 100 MB.')
    with gr.Row():
        with gr.Column():
            video = gr.Video(label='भिडियो (Video)', sources=['upload'], height=320)
            button = gr.Button('जाँच गर्नुहोस् (Check)', variant='primary')
        with gr.Column():
            answer = gr.HTML()
    gr.Markdown('#### समयरेखा (Timeline)')
    timeline = gr.Plot(show_label=False)
    gr.Markdown('#### मोडेललाई प्रभाव पारेका भाग (Areas that influenced the model)')
    pictures = gr.Gallery(show_label=False, columns=4, height='auto', object_fit='contain')
    details = gr.Markdown()
    gr.Markdown('यसले चित्र मात्र जाँच्छ, आवाज जाँच्दैन। '
                'It checks only the picture, not the sound. It can be wrong, especially with new AI tools.')
    button.click(check, video, [answer, timeline, pictures, details])

if __name__ == '__main__':
    page.launch(prevent_thread_lock=True)
    webbrowser.open(page.local_url + '?__theme=light')
    page.block_thread()
