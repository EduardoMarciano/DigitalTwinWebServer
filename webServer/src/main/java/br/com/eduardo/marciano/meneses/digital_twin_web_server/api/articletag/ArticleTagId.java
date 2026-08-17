package br.com.eduardo.marciano.meneses.digital_twin_web_server.api.articletag;

import jakarta.persistence.Column;
import jakarta.persistence.Embeddable;
import lombok.AllArgsConstructor;
import lombok.EqualsAndHashCode;
import lombok.Getter;
import lombok.NoArgsConstructor;
import lombok.Setter;

import java.io.Serializable;

@Embeddable
@Getter @Setter
@EqualsAndHashCode
@NoArgsConstructor
@AllArgsConstructor
public class ArticleTagId implements Serializable {

	@Column(name = "article_id")
	private Long articleId;

	@Column(name = "tag_id")
	private Long tagId;
}
