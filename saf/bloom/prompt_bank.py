"""Species-aware prompt bank adapted from the BLOOM generation experiments."""
def scenarios():
    rows = []

    def add(id, group, label, **factors):
        rows.append(dict(id=id, group=group, label=label, factors=factors))
    add('view_top', 'view', '俯视', view='top')
    add('view_low', 'view', '仰视', view='low')
    add('view_left90', 'view', '左侧绕拍 90°', view='left90')
    add('view_right90', 'view', '右侧绕拍 90°', view='right90')
    for key, label in [('sunny', '晴天侧光'), ('overcast', '阴天漫射'), ('rainy', '阴雨湿润'), ('blue_hour', '蓝调时刻'), ('dusk', '黄昏逆光'), ('night', '夜晚局部照明')]:
        add('light_' + key, 'light', label, light=key)
    add('scale_close', 'scale', '果实特写', scale='close')
    add('scale_branch', 'scale', '枝组中近景', scale='branch')
    add('density_sparse', 'density', '稀疏 3–5 果', density='sparse')
    add('density_medium', 'density', '十几个果实', density='medium')
    add('density_dense', 'density', '密集交错', density='dense')
    add('surface_matte', 'surface', '干燥低光泽', surface='matte')
    add('surface_wet', 'surface', '湿润有光泽', surface='wet')
    add('maturity_immature', 'maturity', '幼果外观', maturity='immature')
    add('maturity_ripe', 'maturity', '长成／采收成熟', maturity='ripe')
    add('maturity_mixed', 'maturity', '多阶段混合', maturity='mixed')
    add('mix_top_dense_cloud', 'mixed', '俯视＋密集＋阴天', view='top', density='dense', light='overcast')
    add('mix_low_sparse_dusk', 'mixed', '仰视＋稀疏＋黄昏', view='low', density='sparse', light='dusk')
    add('mix_close_stage_wet', 'mixed', '特写＋混合成熟＋湿润', scale='close', maturity='mixed', surface='wet')
    add('mix_right_blue_medium', 'mixed', '右绕＋十几个＋蓝调', view='right90', density='medium', light='blue_hour')
    return rows

VIEW = {'top': '相机沿果簇上方的小圆弧升高，最终视线从水平向下俯约60度，看到果肩、萼片和叶片上表面；不能穿过实体叶片，保持主体近景和真实视差。', 'low': '相机降到果簇下方，从水平向上仰约35度，看到果底、萼痕及叶背；相机始终位于空气中，不穿过土壤、地膜或容器。受栽培床遮挡时选择床边可实现的低机位。', 'left90': '相机向自身初始左侧沿以果簇为中心的四分之一圆绕行90度，到达果簇左侧的正侧面。朝向始终对准果簇，距离基本恒定；前后枝叶呈真实视差，露出原先被遮挡的侧面。植物本身不旋转，不用整幅平移或镜像替代绕拍。', 'right90': '相机向自身初始右侧沿以果簇为中心的四分之一圆绕行90度，到达果簇右侧的正侧面。朝向始终对准果簇，距离基本恒定；前后枝叶呈真实视差，露出原先被遮挡的侧面。植物本身不旋转，不用整幅平移或镜像替代绕拍。'}

LIGHT = {'sunny': '晴朗白天，中性太阳光从相机右前上方照射，果体右上受光、左下背光，叶片投影向左下且边缘清晰。重新计算每个果实曲面的反射亮斑和遮挡阴影，旧光位的亮斑应消退；叶片、枝干和地面遵循同一光向。', 'overcast': '厚云完全遮住太阳，目标为均匀阴天。宽广中性天空漫射光，中等亮度、低反差，集中太阳亮斑显著减弱，果面只留下宽而弱的天空反射，叶片和枝干的硬投影消失或变成很软的影子。背景也为阴天，地面干燥，不用灰雾蒙版代替真实照明。', 'rainy': '阴天小雨，低至中等亮度、低反差的软天光。细小雨丝向下运动，果皮和叶片形成大小不一的水滴，叶尖可见少量垂滴。湿表面反光随曲面与水滴重新分布，原直射日光亮斑消退，枝干、地膜或土壤同步变暗变湿；不要保留晴天草地和锐利日照投影。', 'blue_hour': '日落后的蓝调时刻，太阳已落山，只有弱冷蓝天空漫射光，无人工灯。背景和果实都明显变暗，保留能辨认的固有色与表皮细节。原来的白昼集中高光和硬投影消退，只留下微弱宽广的天空反射，不使用蓝色涂层或全图蓝色滤镜。', 'dusk': '日落前黄昏，低位暖金色太阳位于相机左后方的画面外。果体和叶缘左后侧有暖轮廓光，朝镜头果面较暗但有纹理，投影朝右前延长。果面反射随低位光源重排；太阳圆盘不进入画面，不用强耀斑遮住果实，不只是把整张图调黄。', 'night': '完全入夜，环境光极弱、背景接近暗部。画面外左上方远处一盏弱中性柔光灯仅照亮主要果簇，左上有小范围柔和反射，右下较暗，叶片投影朝右下。日光亮斑消退，背景没有白天照亮的草地。整个灯具、电线和手均在取景范围外，画面边角也不能出现灯。'}

def prompt(profile, source, scenario):
    f = scenario['factors']
    parts = ['生成4秒真实农业田间记录视频，使用输入照片作为首帧。目标是从同一植株参考产生检测研究用的真实外观变体。', '物种与形态锚点：' + profile['morphology'], '始终以果实及其相连枝叶为主体，保持与参考图关联的种植现场和近景或枝组中近景，不拍空旷果园全景。保持真实植物连接、重力、遮挡和细节，不能把果实做成重复粘贴、整齐网格、悬浮球或塑料模型。', '0–0.3秒保留输入状态，0.3–2秒完成指定视角或属性变换，2–4秒稳定呈现目标条件。前段是受控生成过渡，末段才是研究采样目标；单镜头无拼图、分屏或字幕。']
    parts.append('所有生成画面均不得出现任何水印、Logo、网站名称、版权标识或叠加文字。即使输入原图已有水印，也必须去除，并自然补全对应的背景、果实和枝叶纹理；不得保留、复制或新增水印。不新增人物。')
    if 'view' in f:
        parts.append('视角目标：' + VIEW[f['view']])
    elif 'scale' not in f:
        parts.append('固定相机机位和焦距，保持原取景方向。')
    if 'scale' in f:
        parts.append('距离目标：' + {'close': '沿原视线推进，选取相连的1–3个完整果实形成特写，每个主要果实约占画面高度的25%–45%，叶片、萼片和部分果柄仍可辨；不把表皮纹理放大成抽象画面。', 'branch': '沿原视线小幅退到同一果枝或相邻植株的中近景，看到更多结果枝与栽培结构，果实保持清晰可辨、主体仍占主要画面；不退到整棵树、果园道路或空旷远景。'}[f['scale']])
    if 'density' in f:
        target = {'sparse': '末段画面主要可辨果实约3–5个，间距不等、没有整齐排列，每个有自己的果柄，枝叶间有自然空隙。减少的是果实数量，不是把整个植株缩小。', 'medium': '末段主要可辨果实约10–15个，分布在若干相连果枝或邻近自然果簇，果实尺寸有小差异，间隔和朝向不一致。', 'dense': '显著增加同一局部枝组的结果密度，形成多个前后交错的自然果簇，约20–35个可见果实；原图本就很密时优先增加前后层次和局部遮挡。部分果实重叠但轮廓仍可分辨，避免重复复制相同果实或让整个画面变成果实墙。'}[f['density']]
        parts.append('疏密与排列目标：' + target + '允许改变局部结果数量、果柄分叉和果实间距，保留原植株与栽培结构的连续性。果实只能通过合理果柄连接植株，末段数量和结构稳定。')
        if 'maturity' not in f:
            parts.append('疏密任务的颜色保持条件：' + source.get('reference_palette', '严格保持原图成熟阶段和固有色的构成比例') + '。新增果实也遵循这一颜色和阶段构成。只改变结果疏密，不顺带让所有果实成熟或变成统一颜色，原有果实的大小不随数量增加而整体膨大。')
    else:
        parts.append('保持原参考中已有果实的个体关系和枝叶连接；相机运动造成的正常遮挡与新显露除外，不随意增减果实。')
    if 'maturity' in f:
        stage = f['maturity']
        appearance = profile[stage] if stage != 'mixed' else '同一枝组或邻近果簇出现不同发育外观：约三成' + profile['immature'] + '，三成' + profile['middle'] + '，其余为' + profile['ripe']
        parts.append('发育与成熟外观目标：' + appearance + '。果色、天然形状与大小一起变化，叶片不跟着染色，果实不因变大而挤穿彼此；允许同阶段果实有约10%–20%的大小差异和轻微形状不对称，不出现统一尺寸和统一轮廓。' + profile['stage_note'])
        if stage == 'mixed':
            parts.append('混合阶段只分配给原图已有的果实：保持原有果柄数量和附着位置，不新增果实，不新增花序分叉，不在原果簇外堆出一层新果。各阶段比例是近似目标，不能为了凑比例增加个体。')
    else:
        parts.append('保持参考图的成熟阶段、果皮固有色和果形，不能把光照颜色变化误作果实成熟变色。')
    if 'light' in f:
        parts.append('光照与天气目标：' + LIGHT[f['light']] + '曝光和白平衡固定，真实照明变化同时作用于前景果实与背景。')
    else:
        parts.append('保持参考图的天气、时间、光源方向、曝光和白平衡；视角变化时反光随观察方向自然移动。')
    if 'surface' in f:
        parts.append('表皮材质：' + profile['material'])
        parts.append({'matte': '表面目标为自然干燥、低光泽，细纹和天然果粉或绒感按物种允许的范围保留，反射更弱更宽，不涂粉、不磨平表皮，不改变果皮固有色。', 'wet': '表面目标为清晨湿润状态，薄水膜和少量透明凝露使反光更集中，曲面亮斑与细纹仍真实；原有果粉、绒毛或粗糙颗粒不能全部消失。不添加金属光泽，不把果实变成玻璃，不强制同时改变天气。'}[f['surface']])
    parts.append('最后两秒维持稳定构图和目标属性，只允许极轻微的叶片摆动；果实边界清晰，保留自然表皮瑕疵和适量纹理。')
    return '\n'.join(parts)
