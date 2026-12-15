var CloseBtn = document.getElementById('CloseBtn');
var courseLink = document.querySelectorAll('div.courseLinks a');


courseLink.forEach(function(link){
	link.addEventListener('click',function(){
		
		if(link.getAttribute('data-target')!="0"){
		$('#popover-cont').load("pages/modules/"+link.getAttribute('data-target')+".html?id="+Math.ceil(Math.random()*1000));	
		$('#popover-filter').css('display','flex');
		$('body').css('overflow','hidden');
			}
	});
});


CloseBtn.addEventListener('click',function(){
	$('#popover-filter').css('display','none');
	$('#popover-cont').html('<h2>Loading...</html>');
	$('body').css('overflow','auto');
});