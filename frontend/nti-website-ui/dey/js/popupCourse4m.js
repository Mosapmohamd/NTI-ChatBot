var CloseBtn = document.getElementById('CloseBtn');
var courseLink = document.querySelectorAll('div.courseLinks a');


courseLink.forEach(function(link){
	link.addEventListener('click',function(){
		
		if(link.getAttribute('data-target')!="0"){
		$('#part1').load("pages/modules/"+link.getAttribute('data-target')+".html?id="+Math.ceil(Math.random()*1000));
		$('#part2').load("pages/modules/careerDev4m.html?id="+Math.ceil(Math.random()*1000));	
		$('#popover-filter').css('display','flex');
		$('body').css('overflow','hidden');
			}
	});
});


CloseBtn.addEventListener('click',function(){
	$('#popover-filter').css('display','none');
	$('#popover-cont').html(`<div id="part1">
	<h2 class="loading">
		<span class="loader">
			<svg class="circular" viewbox="25 25 50 50">
				<circle class="path" cx="50" cy="50" r="20" fill="none" stroke-width="3" stroke-miterlimit="10"></circle></svg>
				</span> Loading Part 1: Technical Program...
			</h2>
		</div>
	<div id="part2">
		<h2 class="loading">
			<span class="loader">
				<svg class="circular" viewbox="25 25 50 50">
					<circle class="path" cx="50" cy="50" r="20" fill="none" stroke-width="3" stroke-miterlimit="10"></circle></svg>
					</span> Loading Part 2: Career development...
				</h2>
			</div>`);
	$('body').css('overflow','auto');
});
