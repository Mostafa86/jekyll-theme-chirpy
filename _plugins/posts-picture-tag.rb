module Jekyll
  class PictureTag < Liquid::Tag
    def initialize(tag_name, params_string, tokens)
      super
      bind_params(eval("{#{params_string}}"))
    end

    def bind_params(params)
      @id = params[:id]
      @light_version = params[:light_version]
      @dark_version  = params[:dark_version]
    end

    def render(context)
      %(<div id="chart-#{@id}"><div class="hidden" data-theme-mode="dark"><img src="#{@dark_version}"/></div><div class="hidden" data-theme-mode="light"><img src="#{@light_version}"/></div></div>)
    end
  end
end

Liquid::Template.register_tag('picture_tag', Jekyll::PictureTag)